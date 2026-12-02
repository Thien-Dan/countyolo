"""Stage 3 (track-level): Sparse ROI-DINOv2 appearance, Zero-Shot EVA02-CLIP verify, and Global Stitching."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_CLIP_POS_TEMPLATES = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "{}",
)
_CLIP_NEGATIVE_CONCEPTS = (
    "a building facade with windows",
    "a brick or concrete wall",
    "a wall light fixture or lamp",
    "a metal fence, railing, or pole",
    "a street sign or billboard",
    "an asphalt road or sidewalk pavement",
    "a ceiling or floor surface",
    "trees, foliage, or sky",
)


def _otsu(values: list[float]) -> float | None:
    """Find the split of finite, 1D scores with maximal between-class variance."""
    ordered = np.sort(values)
    cuts = np.flatnonzero(np.diff(ordered) > 1e-8) + 1
    if not len(cuts):
        return None
    sums = np.cumsum(ordered)
    low = sums[cuts - 1] / cuts
    high = (sums[-1] - sums[cuts - 1]) / (len(ordered) - cuts)
    split = cuts[np.argmax(cuts * (len(ordered) - cuts) * (high - low) ** 2)]
    return float((ordered[split - 1] + ordered[split]) / 2)


@dataclass
class _TrackEntry:
    embedding_sum: np.ndarray
    scores: list[float] = field(default_factory=list)
    temporal_cosines: list[tuple[int, float]] = field(default_factory=list)
    last_frame: int = -2
    last_vector: np.ndarray | None = None
    roi_embedding: np.ndarray | None = None
    start_embedding: np.ndarray | None = None
    end_embedding: np.ndarray | None = None


def _unit_vec(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return (vector / norm).astype(np.float64, copy=False)


def _select_track_frames(
    items: list[tuple[int, tuple[float, list[float], list[float]]]],
    max_crops: int,
) -> list[tuple[int, tuple[float, list[float], list[float]]]]:
    if len(items) <= max_crops:
        return items
    picked: set[int] = set()
    for idx in (0, 1, len(items) - 2, len(items) - 1):
        if 0 <= idx < len(items) and len(picked) < max_crops:
            picked.add(idx)
    if len(picked) < max_crops:
        best_idx = max(range(len(items)), key=lambda i: (items[i][1][0], -items[i][0]))
        picked.add(best_idx)
    if len(picked) < max_crops:
        for idx in np.linspace(0, len(items) - 1, max_crops, dtype=int).tolist():
            if len(picked) >= max_crops:
                break
            picked.add(idx)
    return [items[i] for i in sorted(picked)]


def _box_weight_grid(bounds: tuple[float, float, float, float], grid_h: int, grid_w: int) -> np.ndarray:
    u1, v1, u2, v2 = bounds
    xs = np.linspace(0.0, 1.0, grid_w + 1, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, grid_h + 1, dtype=np.float32)
    wx = np.clip(np.minimum(xs[1:], u2) - np.maximum(xs[:-1], u1), 0.0, None) * grid_w
    wy = np.clip(np.minimum(ys[1:], v2) - np.maximum(ys[:-1], v1), 0.0, None) * grid_h
    return (0.15 + 0.85 * np.outer(wy, wx)).reshape(-1)


class FrozenDINOv2:
    """Lazy-imported frozen DINOv2 patch encoder for ROI track embeddings."""

    def __init__(self, model_name: str, revision: str) -> None:
        import torch
        from transformers import Dinov2Model

        attn = {"attn_implementation": "sdpa"} if getattr(Dinov2Model, "_supports_sdpa", False) else {}
        self.vit = Dinov2Model.from_pretrained(model_name, revision=revision, **attn).eval()
        self.vit.requires_grad_(False)
        self.dim = self.vit.config.hidden_size
        self.patch_size = self.vit.config.patch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    def to(self, device: Any) -> "FrozenDINOv2":
        self.vit.to(device)
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def encode_crops(self, images: Any, crop_size: int = 224) -> Any:
        import torch
        from torch.nn import functional as F

        with torch.no_grad():
            resized = F.interpolate(images, (crop_size, crop_size), mode="bilinear", align_corners=False)
            normed = (resized - self.mean.to(resized.device)) / self.std.to(resized.device)
            tokens = self.vit(pixel_values=normed).last_hidden_state
            grid = crop_size // self.patch_size
            return tokens[:, -grid * grid :].transpose(1, 2).reshape(images.shape[0], self.dim, grid, grid)


class TrackAppearance:
    """Collect tight per-track ROI DINOv2 appearance descriptors (`O(N)` over tracks)."""

    def __init__(self, encoder: FrozenDINOv2, device: Any) -> None:
        self.encoder = encoder
        self.device = device
        self.tracks: dict[int, _TrackEntry] = {}

    def refine_with_crops(
        self,
        frames: list[dict],
        frame_paths: list[Path],
        size_wh: tuple[int, int],
        *,
        crop_size: int = 224,
        max_crops_per_track: int = 5,
        batch_size: int = 64,
    ) -> None:
        if not frames or not frame_paths or max_crops_per_track <= 0:
            return
        by_track: dict[int, dict[int, tuple[float, list[float], list[float]]]] = defaultdict(dict)
        for frame in frames:
            fidx = frame.get("frame_index", -1)
            if fidx < 0 or fidx >= len(frame_paths):
                continue
            for point in frame.get("confirmed", ()):
                identity = point.get("object_id")
                xy = point.get("xy")
                box_wh = point.get("box_wh")
                if identity is None or xy is None or box_wh is None:
                    continue
                if float(box_wh[0]) <= 0.0 or float(box_wh[1]) <= 0.0:
                    continue
                score = float(point.get("score", 0.0))
                row = by_track[identity]
                if fidx not in row or score > row[fidx][0]:
                    row[fidx] = (score, [float(xy[0]), float(xy[1])], [float(box_wh[0]), float(box_wh[1])])
        if not by_track:
            return
        track_scores = {i: [v[0] for _, v in sorted(obs.items())] for i, obs in by_track.items()}

        by_frame: dict[int, list[tuple[int, list[float], list[float]]]] = defaultdict(list)
        for identity, obs in by_track.items():
            for fidx, (_, xy, box_wh) in _select_track_frames(sorted(obs.items()), max_crops_per_track):
                by_frame[fidx].append((identity, xy, box_wh))

        crop_requests: list[tuple[int, int, np.ndarray, tuple[float, float, float, float]]] = []
        for fidx in sorted(by_frame):
            with Image.open(frame_paths[fidx]) as image:
                rgb = image.convert("RGB")
                img_w, img_h = rgb.size
                if img_w <= 0 or img_h <= 0:
                    img_w, img_h = size_wh
                for identity, xy, box_wh in by_frame[fidx]:
                    cx, cy = xy
                    bw, bh = box_wh
                    ox1, oy1 = cx - 0.5 * bw, cy - 0.5 * bh
                    ox2, oy2 = cx + 0.5 * bw, cy + 0.5 * bh
                    pad = 0.15 * max(bw, bh)
                    x1 = max(0, int(np.floor(ox1 - pad)))
                    y1 = max(0, int(np.floor(oy1 - pad)))
                    x2 = min(img_w, int(np.ceil(ox2 + pad)))
                    y2 = min(img_h, int(np.ceil(oy2 + pad)))
                    if x2 - x1 < 4:
                        x1 = max(0, min(img_w - 4, round(cx) - 2))
                        x2 = min(img_w, x1 + 4)
                    if y2 - y1 < 4:
                        y1 = max(0, min(img_h - 4, round(cy) - 2))
                        y2 = min(img_h, y1 + 4)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = rgb.crop((x1, y1, x2, y2)).resize((crop_size, crop_size), Image.BILINEAR)
                    cw, ch = float(x2 - x1), float(y2 - y1)
                    bounds = (
                        float(np.clip((ox1 - x1) / cw, 0.0, 1.0)),
                        float(np.clip((oy1 - y1) / ch, 0.0, 1.0)),
                        float(np.clip((ox2 - x1) / cw, 0.0, 1.0)),
                        float(np.clip((oy2 - y1) / ch, 0.0, 1.0)),
                    )
                    crop_requests.append((identity, fidx, np.asarray(crop, dtype=np.uint8), bounds))
        if not crop_requests:
            return

        import torch
        from torch.nn import functional as F

        run_device = self.device
        first_param = next(self.encoder.vit.parameters(), None)
        if first_param is not None:
            run_device = first_param.device

        per_track: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        with torch.no_grad():
            for start in range(0, len(crop_requests), max(1, batch_size)):
                chunk = crop_requests[start : start + max(1, batch_size)]
                images = np.stack([item[2] for item in chunk], axis=0)
                batch = torch.from_numpy(images).to(run_device).permute(0, 3, 1, 2).float() / 255.0
                tokens = self.encoder.encode_crops(batch, crop_size).float()
                grid_h, grid_w = int(tokens.shape[-2]), int(tokens.shape[-1])
                weights_np = np.stack([_box_weight_grid(item[3], grid_h, grid_w) for item in chunk], axis=0)
                weights = torch.from_numpy(weights_np).to(tokens.device, dtype=tokens.dtype)
                with torch.autocast(device_type=tokens.device.type, enabled=False):
                    pooled = (tokens.flatten(2) * weights[:, None, :]).sum(dim=2)
                    vectors = F.normalize(pooled, dim=1).cpu().numpy()
                for (identity, fidx, _, _), vector in zip(chunk, vectors):
                    per_track[identity].append((fidx, vector))

        for identity, items in per_track.items():
            items.sort(key=lambda pair: pair[0])
            vecs = np.stack([vec for _, vec in items], axis=0)
            roi = _unit_vec(vecs.sum(axis=0))
            if roi is None:
                continue
            start_emb = _unit_vec(vecs[:2].sum(axis=0))
            end_emb = _unit_vec(vecs[-2:].sum(axis=0))
            temporal = [
                (items[k][0], float(np.clip(vecs[k] @ vecs[k - 1], -1.0, 1.0)))
                for k in range(1, len(items))
                if items[k][0] == items[k - 1][0] + 1
            ]
            self.tracks[identity] = _TrackEntry(
                embedding_sum=roi.astype(np.float32, copy=True),
                scores=track_scores[identity],
                temporal_cosines=temporal,
                last_frame=items[-1][0],
                last_vector=vecs[-1].copy(),
                roi_embedding=roi,
                start_embedding=start_emb,
                end_embedding=end_emb,
            )


def _score_clip_embeddings(
    track_vecs: dict[int, np.ndarray],
    pos_emb: np.ndarray,
    neg_embs: np.ndarray,
    neg_labels: tuple[str, ...] | list[str],
    *,
    self_exclusion_cosine: float = 0.55,
    neg_floor: float = 0.24,
    min_margin: float = 0.03,
) -> dict:
    """Reject background false-positive tracks that clearly match generic background concepts."""
    pos_unit = _unit_vec(np.asarray(pos_emb, dtype=np.float64))
    neg_arr = np.asarray(neg_embs, dtype=np.float64)
    if pos_unit is None or neg_arr.ndim != 2 or len(neg_arr) == 0:
        return {
            "status": "skipped",
            "neg_floor": float(neg_floor),
            "min_margin": float(min_margin),
            "active_negatives": [],
            "excluded_negatives": list(neg_labels),
            "pos_scores": {},
            "neg_scores": {},
            "best_neg_labels": {},
            "rejected_ids": {},
        }
    neg_norms = np.linalg.norm(neg_arr, axis=1, keepdims=True)
    valid_neg = np.isfinite(neg_norms[:, 0]) & (neg_norms[:, 0] > 0.0)
    neg_units = np.zeros_like(neg_arr, dtype=np.float64)
    neg_units[valid_neg] = neg_arr[valid_neg] / neg_norms[valid_neg]

    text_sims = neg_units @ pos_unit
    active_negatives: list[str] = []
    excluded_negatives: list[str] = []
    active_indices: list[int] = []
    for idx, label in enumerate(neg_labels):
        if valid_neg[idx] and float(text_sims[idx]) < self_exclusion_cosine:
            active_indices.append(idx)
            active_negatives.append(str(label))
        else:
            excluded_negatives.append(str(label))

    if not track_vecs or not active_indices:
        return {
            "status": "skipped",
            "neg_floor": float(neg_floor),
            "min_margin": float(min_margin),
            "active_negatives": active_negatives,
            "excluded_negatives": excluded_negatives,
            "pos_scores": {},
            "neg_scores": {},
            "best_neg_labels": {},
            "rejected_ids": {},
        }

    active_embs = neg_units[active_indices]
    pos_scores: dict[int, float] = {}
    neg_scores: dict[int, float] = {}
    best_neg_labels: dict[int, str] = {}
    rejected_ids: dict[int, list[str]] = {}
    for identity in sorted(track_vecs):
        vec = _unit_vec(np.asarray(track_vecs[identity], dtype=np.float64))
        if vec is None:
            continue
        pos_score = float(np.clip(vec @ pos_unit, -1.0, 1.0))
        sims = np.clip(active_embs @ vec, -1.0, 1.0)
        best_idx = int(np.argmax(sims))
        neg_score = float(sims[best_idx])
        best_label = active_negatives[best_idx]
        pos_scores[identity] = pos_score
        neg_scores[identity] = neg_score
        best_neg_labels[identity] = best_label
        if neg_score >= neg_floor and (neg_score - pos_score) >= min_margin:
            rejected_ids[identity] = [f"clip_background:{best_label}"]

    return {
        "status": "applied",
        "neg_floor": float(neg_floor),
        "min_margin": float(min_margin),
        "active_negatives": active_negatives,
        "excluded_negatives": excluded_negatives,
        "pos_scores": pos_scores,
        "neg_scores": neg_scores,
        "best_neg_labels": best_neg_labels,
        "rejected_ids": rejected_ids,
    }


def _square_context_crop(
    rgb: Image.Image, xy: list[float], box_wh: list[float], *, pad_scale: float = 1.35
) -> Image.Image | None:
    img_w, img_h = rgb.size
    if img_w <= 0 or img_h <= 0:
        return None
    cx, cy = float(xy[0]), float(xy[1])
    bw, bh = max(float(box_wh[0]), 1.0), max(float(box_wh[1]), 1.0)
    side = min(float(min(img_w, img_h)), max(16.0, pad_scale * max(bw, bh)))
    x1 = round(cx - 0.5 * side)
    y1 = round(cy - 0.5 * side)
    x1 = max(0, min(x1, max(0, img_w - round(side))))
    y1 = max(0, min(y1, max(0, img_h - round(side))))
    x2 = min(img_w, x1 + max(4, round(side)))
    y2 = min(img_h, y1 + max(4, round(side)))
    if x2 <= x1 or y2 <= y1:
        return None
    return rgb.crop((x1, y1, x2, y2))


class CLIPTrackVerifier:
    """Zero-shot EVA02-CLIP track verifier contrasting target prompt against background concepts."""

    def __init__(
        self,
        pretrained: str = "merged2b_s6b_b61k",
        device: Any = "cpu",
        *,
        arch: str = "EVA02-L-14-336",
    ) -> None:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        model.requires_grad_(False).eval()
        self.model = model.to(device)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.device = device

    def to(self, device: Any) -> "CLIPTrackVerifier":
        self.model.to(device)
        self.device = device
        return self

    def verify_tracks(
        self,
        frames: list[dict],
        frame_paths: list[Path],
        prompt: str,
        *,
        max_crops_per_track: int = 3,
        batch_size: int = 64,
        neg_floor: float = 0.24,
        min_margin: float = 0.03,
        self_exclusion_cosine: float = 0.55,
    ) -> dict:
        if not frames or not frame_paths or max_crops_per_track <= 0:
            return _score_clip_embeddings(
                {},
                np.empty((0,), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                _CLIP_NEGATIVE_CONCEPTS,
                self_exclusion_cosine=self_exclusion_cosine,
                neg_floor=neg_floor,
                min_margin=min_margin,
            )

        by_track: dict[int, dict[int, tuple[float, list[float], list[float]]]] = defaultdict(dict)
        for frame in frames:
            fidx = frame.get("frame_index", -1)
            if fidx < 0 or fidx >= len(frame_paths):
                continue
            for point in frame.get("confirmed", ()):
                identity = point.get("object_id")
                xy = point.get("xy")
                box_wh = point.get("box_wh")
                if identity is None or xy is None or box_wh is None:
                    continue
                if float(box_wh[0]) <= 0.0 or float(box_wh[1]) <= 0.0:
                    continue
                score = float(point.get("score", 0.0))
                row = by_track[identity]
                if fidx not in row or score > row[fidx][0]:
                    row[fidx] = (score, [float(xy[0]), float(xy[1])], [float(box_wh[0]), float(box_wh[1])])

        by_frame: dict[int, list[tuple[int, list[float], list[float]]]] = defaultdict(list)
        for identity, obs in by_track.items():
            for fidx, (_, xy, box_wh) in _select_track_frames(sorted(obs.items()), max_crops_per_track):
                by_frame[fidx].append((identity, xy, box_wh))

        crop_requests: list[tuple[int, Any]] = []
        for fidx in sorted(by_frame):
            with Image.open(frame_paths[fidx]) as image:
                rgb = image.convert("RGB")
                for identity, xy, box_wh in by_frame[fidx]:
                    crop = _square_context_crop(rgb, xy, box_wh)
                    if crop is not None:
                        crop_requests.append((identity, self.preprocess(crop)))

        if not crop_requests:
            return _score_clip_embeddings(
                {},
                np.empty((0,), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                _CLIP_NEGATIVE_CONCEPTS,
                self_exclusion_cosine=self_exclusion_cosine,
                neg_floor=neg_floor,
                min_margin=min_margin,
            )

        import torch
        from torch.nn import functional as F

        run_device = self.device
        first_param = next(self.model.parameters(), None)
        if first_param is not None:
            run_device = first_param.device

        clean_prompt = str(prompt).strip() or "object"
        pos_texts = [tpl.format(clean_prompt) for tpl in _CLIP_POS_TEMPLATES]
        pos_tokens = self.tokenizer(pos_texts).to(run_device)
        neg_tokens = self.tokenizer(list(_CLIP_NEGATIVE_CONCEPTS)).to(run_device)

        dev_type = getattr(run_device, "type", "cpu")
        use_amp = dev_type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        per_track: dict[int, list[np.ndarray]] = defaultdict(list)

        with torch.no_grad():
            with torch.autocast(dev_type, enabled=use_amp, dtype=amp_dtype):
                pos_feats = F.normalize(self.model.encode_text(pos_tokens).float(), dim=-1)
                pos_emb = F.normalize(pos_feats.mean(dim=0, keepdim=True), dim=-1)[0].cpu().numpy()
                neg_embs = F.normalize(self.model.encode_text(neg_tokens).float(), dim=-1).cpu().numpy()

            for start in range(0, len(crop_requests), max(1, batch_size)):
                chunk = crop_requests[start : start + max(1, batch_size)]
                batch = torch.stack([item[1] for item in chunk], dim=0).to(run_device)
                with torch.autocast(dev_type, enabled=use_amp, dtype=amp_dtype):
                    img_feats = F.normalize(self.model.encode_image(batch).float(), dim=-1).cpu().numpy()
                for (identity, _), vec in zip(chunk, img_feats):
                    per_track[identity].append(vec)

        track_vecs: dict[int, np.ndarray] = {}
        for identity, vecs in per_track.items():
            mean_vec = _unit_vec(np.sum(np.stack(vecs, axis=0), axis=0))
            if mean_vec is not None:
                track_vecs[identity] = mean_vec

        return _score_clip_embeddings(
            track_vecs,
            pos_emb,
            neg_embs,
            _CLIP_NEGATIVE_CONCEPTS,
            self_exclusion_cosine=self_exclusion_cosine,
            neg_floor=neg_floor,
            min_margin=min_margin,
        )


def _filter_tracks(
    tracks: dict[int, _TrackEntry],
    frame_counts: dict[int, int],
    persistence_window: int,
    *,
    full_frame_counts: dict[int, int] | None = None,
    min_anchor_count: int = 2,
    detector_threshold: float = 0.26,
) -> dict:
    ids = sorted(tracks)
    full_frame_counts = full_frame_counts or {}
    full_frame_ratio = {i: n / frame_counts[i] for i, n in full_frame_counts.items()}
    short_slice_only = {
        i for i, ratio in full_frame_ratio.items() if ratio == 0 and frame_counts[i] <= persistence_window + 2
    }
    full_frame_ids = [i for i in ids if full_frame_counts.get(i, 0) > 0]
    use_full_frame = len(full_frame_ids) >= min_anchor_count
    pool = full_frame_ids if use_full_frame else ids
    scores = {i: float(np.median(tracks[i].scores)) for i in ids}
    boundary = _otsu([scores[i] for i in pool])
    anchors = [i for i in pool if boundary is not None and scores[i] > boundary]
    if len(anchors) < min_anchor_count <= len(pool):
        anchors = sorted(pool, key=lambda i: (-scores[i], i))[:min_anchor_count]
    report = {
        "anchors": anchors,
        "anchor_source": "full_frame" if use_full_frame else "detector_score",
        "anchor_score_split": boundary,
        "full_frame_ratio": full_frame_ratio,
    }
    rejected = {i: ["slice_only_missing_appearance"] for i in sorted(short_slice_only - tracks.keys())}
    if len(anchors) < min_anchor_count:
        rejected.update({i: ["slice_only_missing_anchors"] for i in sorted(short_slice_only & tracks.keys())})
        status = "insufficient_samples" if len(ids) < 4 else "insufficient_anchors"
        return {**report, "rejected_ids": rejected, "status": status}

    use_roi = len(anchors) >= min_anchor_count and all(
        tracks[i].roi_embedding is not None for i in anchors
    )
    vectors = np.stack(
        [
            tracks[i].roi_embedding
            if use_roi and tracks[i].roi_embedding is not None
            else tracks[i].embedding_sum
            for i in ids
        ]
    ).astype(np.float64, copy=False)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    rows = {identity: row for row, identity in enumerate(ids)}
    anchor_rows = [rows[identity] for identity in anchors]
    anchor_vecs = vectors[anchor_rows]
    similarities = vectors @ anchor_vecs.T
    similarities[anchor_rows, np.arange(len(anchors))] = -np.inf
    cosine = np.clip(similarities.max(axis=1), -1, 1).astype(np.float64)
    anchor_cosine = cosine[anchor_rows]
    dino_median = float(np.median(anchor_cosine))
    dino_mad = float(np.median(np.abs(anchor_cosine - dino_median)))
    if len(anchor_rows) >= 2:
        anchor_pair_sim = anchor_vecs @ anchor_vecs.T
        tri_r, tri_c = np.triu_indices(len(anchor_rows), k=1)
        off_diag = np.clip(anchor_pair_sim[tri_r, tri_c], -1.0, 1.0)
        pairwise_median = float(np.median(off_diag))
        pairwise_mad = float(np.median(np.abs(off_diag - pairwise_median)))
    else:
        pairwise_median = 0.0
        pairwise_mad = 0.0
    mad_floor = max(dino_mad, 0.03)
    dino_cut = dino_median - 1.5 * dino_mad
    if use_roi:
        persistence_cut = max(0.35, dino_median - 2.5 * mad_floor)
        short_slice_cut = max(0.40, dino_median - 1.5 * mad_floor)
    else:
        persistence_cut = max(0.65, dino_median - 2.5 * mad_floor)
        short_slice_cut = max(0.68, dino_median - 1.5 * mad_floor)
    protected = cosine >= dino_cut - 1e-7
    if use_roi:
        combined = 0.40 * np.asarray([scores[i] for i in ids]) + 0.60 * np.clip(cosine, 0.0, 1.0)
    else:
        combined = 0.25 * np.asarray([scores[i] for i in ids]) + 0.75 * ((cosine + 1.0) / 2.0)
    otsu_cut = _otsu(combined.tolist())
    spread = float(combined.std())
    mean_gap = 0.0
    if otsu_cut is not None:
        low = combined <= otsu_cut
        mean_gap = float(combined[~low].mean() - combined[low].mean())
    if otsu_cut is not None and mean_gap >= 0.15 and spread >= 0.06:
        cut, method = otsu_cut, "otsu"
    else:
        center = float(np.median(combined))
        cut = center - 2.5 * float(np.median(np.abs(combined - center)))
        method = "lower_mad"
    preserved = {
        identity
        for identity, similarity in zip(ids, cosine)
        if method == "lower_mad"
        and frame_counts.get(identity, 0) >= max(6, 2 * persistence_window)
        and similarity >= persistence_cut
    }
    for identity, confidence, similarity, dino_protected in zip(ids, combined, cosine, protected):
        if identity in short_slice_only:
            reasons = []
            if similarity < short_slice_cut:
                reasons.append("slice_only_low_dino_similarity")
            if scores[identity] < detector_threshold:
                reasons.append("slice_only_low_detector_score")
            if reasons:
                rejected[identity] = reasons
                continue
        if dino_protected or identity in preserved:
            continue
        if confidence < cut:
            rejected[identity] = ["low_combined_score"]
    return {
        **report,
        "embedding_source": "roi_crop" if use_roi else "full_frame",
        "combined_score_split": cut,
        "combined_score_filter": method,
        "combined_score_std": spread,
        "otsu_mean_gap": mean_gap,
        "dino_similarity": dict(zip(ids, cosine.tolist())),
        "anchor_dino_median": dino_median,
        "anchor_dino_mad": dino_mad,
        "anchor_pairwise_median": pairwise_median,
        "anchor_pairwise_mad": pairwise_mad,
        "dino_protected_ids": [identity for identity, keep in zip(ids, protected) if keep],
        "persistence_protected_ids": sorted(preserved),
        "persistence_min_cosine": persistence_cut,
        "short_slice_min_cosine": short_slice_cut,
        "combined_scores": dict(zip(ids, combined.tolist())),
        "rejected_ids": rejected,
        "status": "applied",
    }


@dataclass(frozen=True)
class FallbackEvidence:
    detector_threshold: float
    window: int
    min_cosine: float

    def supports(self, track: _TrackEntry | None) -> bool:
        if track is None:
            return False
        if sum(score > self.detector_threshold for score in track.scores) >= self.window:
            return True
        last_frame, streak = -2, 0
        for frame, similarity in track.temporal_cosines:
            if similarity < self.min_cosine:
                streak = 0
            else:
                streak = streak + 1 if frame == last_frame + 1 else 1
                if streak >= self.window - 1:
                    return True
            last_frame = frame
        return False


def _linear_sum_assignment_fallback(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-cost bipartite matching fallback when scipy is unavailable."""
    n_rows, n_cols = cost.shape
    transposed = n_rows > n_cols
    mat = cost.T if transposed else cost
    rows, cols = mat.shape
    u = np.zeros(rows + 1, dtype=np.float64)
    v = np.zeros(cols + 1, dtype=np.float64)
    p = np.zeros(cols + 1, dtype=np.int64)
    way = np.zeros(cols + 1, dtype=np.int64)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = mat[i0 - 1]
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = float(row_cost[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind, col_ind = [], []
    for j in range(1, cols + 1):
        if p[j] > 0:
            row_ind.append(int(p[j]) - 1)
            col_ind.append(j - 1)
    if transposed:
        return np.asarray(col_ind, dtype=np.int64), np.asarray(row_ind, dtype=np.int64)
    return np.asarray(row_ind, dtype=np.int64), np.asarray(col_ind, dtype=np.int64)


def _solve_assignment(costs: np.ndarray, allowed: np.ndarray) -> dict[int, int]:
    rows = np.flatnonzero(allowed.any(axis=1))
    cols = np.flatnonzero(allowed.any(axis=0))
    if not rows.size or not cols.size:
        return {}
    indices = np.ix_(rows, cols)
    cost = costs[indices].copy()
    mask = allowed[indices]
    cost[~mask] = min(cost.shape) + 1.0
    try:
        from scipy.optimize import linear_sum_assignment

        old, new = linear_sum_assignment(cost)
    except ImportError:
        old, new = _linear_sum_assignment_fallback(cost)
    return {int(rows[i]): int(cols[j]) for i, j in zip(old, new) if mask[i, j]}


def _box_iou_iom(point_a: dict, point_b: dict) -> tuple[float, float]:
    ax, ay = float(point_a["xy"][0]), float(point_a["xy"][1])
    aw, ah = float(point_a["box_wh"][0]), float(point_a["box_wh"][1])
    bx, by = float(point_b["xy"][0]), float(point_b["xy"][1])
    bw, bh = float(point_b["box_wh"][0]), float(point_b["box_wh"][1])
    inter_w = max(0.0, min(ax + 0.5 * aw, bx + 0.5 * bw) - max(ax - 0.5 * aw, bx - 0.5 * bw))
    inter_h = max(0.0, min(ay + 0.5 * ah, by + 0.5 * bh) - max(ay - 0.5 * ah, by - 0.5 * bh))
    inter = inter_w * inter_h
    area_a = max(aw * ah, 1e-6)
    area_b = max(bw * bh, 1e-6)
    return inter / max(area_a + area_b - inter, 1e-6), inter / min(area_a, area_b)


def _median_box_area(rows: list[tuple[int, dict]]) -> float:
    areas = [
        max(float(point["box_wh"][0]) * float(point["box_wh"][1]), 1e-6)
        for _, point in rows
        if "box_wh" in point
    ]
    return float(np.median(areas)) if areas else 0.0


def _collapse_groups(
    parents: dict[int, int],
    histories: dict[int, dict[int, dict]],
    full_vec: dict[int, np.ndarray],
    start_vec: dict[int, np.ndarray],
    end_vec: dict[int, np.ndarray],
) -> tuple[
    dict[int, dict[int, dict]],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    members: dict[int, list[int]] = defaultdict(list)
    for identity in histories:
        root = identity
        while root in parents:
            root = parents[root]
        members[root].append(identity)
    out_hist: dict[int, dict[int, dict]] = {}
    out_full: dict[int, np.ndarray] = {}
    out_start: dict[int, np.ndarray] = {}
    out_end: dict[int, np.ndarray] = {}
    for root, group in members.items():
        merged: dict[int, dict] = {}
        for member in group:
            for fidx, point in histories[member].items():
                if fidx not in merged or point.get("score", 0.0) > merged[fidx].get("score", 0.0):
                    merged[fidx] = point
        out_hist[root] = merged
        earliest = min(group, key=lambda m: (min(histories[m]), m))
        latest = max(group, key=lambda m: (max(histories[m]), m))
        out_start[root] = start_vec[earliest]
        out_end[root] = end_vec[latest]
        combined = _unit_vec(np.sum([full_vec[m] for m in group], axis=0))
        out_full[root] = full_vec[root] if combined is None else combined
    return out_hist, out_full, out_start, out_end


def _stitch(
    frames: list[dict],
    kept: set[int],
    tracks: dict[int, _TrackEntry],
    radius: float,
    max_gap: int,
    *,
    dino_median: float = 0.0,
    dino_mad: float = 0.0,
    pairwise_median: float = 0.0,
    pairwise_mad: float = 0.0,
    revisit_stitch: bool = False,
    camera_motion_ratio: float = 0.0,
) -> tuple[dict[int, int], list[dict]]:
    if radius == 0:
        return {identity: identity for identity in sorted(kept)}, []
    histories: dict[int, dict[int, dict]] = defaultdict(dict)
    for frame in frames:
        for point in frame["confirmed"]:
            identity = point["object_id"]
            if identity in kept:
                row = histories[identity]
                index = frame["frame_index"]
                if index not in row or point["score"] > row[index]["score"]:
                    row[index] = point

    full_vec: dict[int, np.ndarray] = {}
    start_vec: dict[int, np.ndarray] = {}
    end_vec: dict[int, np.ndarray] = {}
    for identity in histories.keys() & tracks.keys():
        track = tracks[identity]
        base = _unit_vec(track.roi_embedding) if track.roi_embedding is not None else _unit_vec(track.embedding_sum)
        if base is None:
            continue
        full_vec[identity] = base
        sv = _unit_vec(track.start_embedding)
        ev = _unit_vec(track.end_embedding)
        start_vec[identity] = base if sv is None else sv
        end_vec[identity] = base if ev is None else ev

    use_roi = bool(full_vec) and any(tracks[i].roi_embedding is not None for i in full_vec)
    if use_roi:
        if pairwise_median > 0.0:
            min_cosine = float(np.clip(pairwise_median + 1.0 * max(pairwise_mad, 0.05), 0.62, 0.84))
        elif dino_median > 0.0:
            min_cosine = float(np.clip(dino_median - 1.0 * max(dino_mad, 0.05), 0.55, 0.88))
        else:
            min_cosine = 0.65
    else:
        min_cosine = max(0.75, dino_median - 2.0 * max(dino_mad, 0.03))

    active_histories = {identity: histories[identity] for identity in full_vec}
    parents: dict[int, int] = {}
    links: list[dict] = []

    # Pass 1A: parallel duplicate tracklets.
    active_ids = sorted(active_histories)
    parallel_candidates = []
    for idx_a, track_a in enumerate(active_ids):
        hist_a = active_histories[track_a]
        len_a = len(hist_a)
        start_a = min(hist_a)
        for track_b in active_ids[idx_a + 1 :]:
            hist_b = active_histories[track_b]
            shared = sorted(hist_a.keys() & hist_b.keys())
            min_len = min(len_a, len(hist_b))
            if len(shared) < max(3, int(np.ceil(0.70 * min_len))):
                continue
            if not all("box_wh" in hist_a[f] and "box_wh" in hist_b[f] for f in shared):
                continue
            ious, ioms = zip(*(_box_iou_iom(hist_a[f], hist_b[f]) for f in shared))
            med_iou = float(np.median(ious))
            med_iom = float(np.median(ioms))
            area_a = _median_box_area([(f, hist_a[f]) for f in shared])
            area_b = _median_box_area([(f, hist_b[f]) for f in shared])
            scale_ratio = (area_b / area_a) if area_a > 0 and area_b > 0 else 1.0
            if not (med_iou >= 0.45 or (med_iom >= 0.65 and 0.45 <= scale_ratio <= 2.2)):
                continue
            cosine = float(np.clip(full_vec[track_a] @ full_vec[track_b], -1.0, 1.0))
            if cosine < min_cosine:
                continue
            start_b = min(hist_b)
            if (len_a, -start_a, -track_a) >= (len(hist_b), -start_b, -track_b):
                keep_id, drop_id = track_a, track_b
            else:
                keep_id, drop_id = track_b, track_a
            cost = 0.5 * (1.0 - max(med_iou, 0.7 * med_iom)) + 0.5 * (1.0 - cosine)
            parallel_candidates.append((cost, -len(shared), keep_id, drop_id, len(shared), cosine))

    for cost, _, keep_id, drop_id, overlap, cosine in sorted(parallel_candidates):
        if drop_id in parents or keep_id in parents:
            continue
        parents[drop_id] = keep_id
        links.append(
            {
                "from_id": keep_id,
                "to_id": drop_id,
                "kind": "parallel_duplicate",
                "frame_overlap": overlap,
                "distance_ratio": 0.0,
                "gap": 0,
                "dino_similarity": cosine,
                "association_cost": cost,
            }
        )

    if parents:
        active_histories, full_vec, start_vec, end_vec = _collapse_groups(
            parents, active_histories, full_vec, start_vec, end_vec
        )

    # Pass 1B: 1-to-1 short-overlap hand-off merging.
    active_ids = sorted(active_histories)
    spans = {i: (min(active_histories[i]), max(active_histories[i])) for i in active_ids}
    ordered_obs = {i: sorted(active_histories[i].items()) for i in active_ids}
    handoff_edges: dict[tuple[int, int], tuple[float, int, float]] = {}
    for old in active_ids:
        sa, ea = spans[old]
        hist_old = active_histories[old]
        end_area = _median_box_area(ordered_obs[old][-3:])
        for new in active_ids:
            if new == old:
                continue
            sb, eb = spans[new]
            if not (sa < sb <= ea < eb and (ea - sb) <= 4):
                continue
            hist_new = active_histories[new]
            shared = sorted(hist_old.keys() & hist_new.keys())
            if not (1 <= len(shared) <= 4):
                continue
            if not all("box_wh" in hist_old[f] and "box_wh" in hist_new[f] for f in shared):
                continue
            ious, ioms = zip(*(_box_iou_iom(hist_old[f], hist_new[f]) for f in shared))
            med_iou = float(np.median(ious))
            med_iom = float(np.median(ioms))
            if not (med_iou >= 0.30 or med_iom >= 0.60):
                continue
            start_area = _median_box_area(ordered_obs[new][:3])
            if end_area > 0 and start_area > 0 and not (0.45 <= start_area / end_area <= 2.2):
                continue
            cosine = float(np.clip(end_vec[old] @ start_vec[new], -1.0, 1.0))
            if cosine < min_cosine:
                continue
            cost = 0.5 * (1.0 - max(med_iou, 0.7 * med_iom)) + 0.5 * (1.0 - cosine)
            handoff_edges[(old, new)] = (cost, len(shared), cosine)

    if handoff_edges:
        old_nodes = sorted({old for old, _ in handoff_edges})
        new_nodes = sorted({new for _, new in handoff_edges})
        old_idx = {node: row for row, node in enumerate(old_nodes)}
        new_idx = {node: col for col, node in enumerate(new_nodes)}
        costs = np.zeros((len(old_nodes), len(new_nodes)), dtype=np.float64)
        allowed = np.zeros((len(old_nodes), len(new_nodes)), dtype=bool)
        for (old, new), (cost, _, _) in handoff_edges.items():
            r, c = old_idx[old], new_idx[new]
            costs[r, c] = cost
            allowed[r, c] = True
        for r, c in _solve_assignment(costs, allowed).items():
            old, new = old_nodes[r], new_nodes[c]
            cost, overlap, cosine = handoff_edges[(old, new)]
            parents[new] = old
            links.append(
                {
                    "from_id": old,
                    "to_id": new,
                    "kind": "overlap_handoff",
                    "frame_overlap": overlap,
                    "distance_ratio": 0.0,
                    "gap": 0,
                    "dino_similarity": cosine,
                    "association_cost": cost,
                }
            )
        active_histories, full_vec, start_vec, end_vec = _collapse_groups(
            parents, active_histories, full_vec, start_vec, end_vec
        )

    # Pass 2: global 1-to-1 Hungarian stitching across non-overlapping gaps.
    distance_unit = max(radius, 0.75)
    observations = {identity: sorted(active_histories[identity].items()) for identity in active_histories}
    starts = sorted((rows[0][0], identity, rows[0][1]) for identity, rows in observations.items())
    start_frames = [frame for frame, _, _ in starts]
    disjoint_edges: dict[tuple[int, int], tuple[float, int, float, float]] = {}
    for old, rows in observations.items():
        if len(rows) < 2:
            continue
        recent = rows[-4:]
        prev_frame, prev = recent[0]
        end, last = recent[-1]
        endpoint = np.asarray(last["xy"], dtype=np.float64)
        last_scale = float(np.linalg.norm(last["box_wh"]))
        end_area = _median_box_area(rows[-3:])
        velocity = (endpoint - prev["xy"]) / (end - prev_frame)
        speed = float(np.linalg.norm(velocity))
        if speed > 0.5 * last_scale:
            velocity *= 0.5 * last_scale / speed
        first_candidate = bisect_right(start_frames, end)
        last_candidate = bisect_right(start_frames, end + max_gap)
        for start, new, first in starts[first_candidate:last_candidate]:
            if new == old:
                continue
            gap = start - end
            start_area = _median_box_area(observations[new][:3])
            if end_area > 0 and start_area > 0 and not (0.45 <= start_area / end_area <= 2.2):
                continue
            scale = max(last_scale, float(np.linalg.norm(first["box_wh"])), 1e-6)
            predicted = endpoint + velocity * gap
            first_xy = np.asarray(first["xy"], dtype=np.float64)
            distance = (
                float(min(np.linalg.norm(predicted - first_xy), np.linalg.norm(endpoint - first_xy))) / scale
            )
            max_dist = distance_unit * (1.0 + 0.15 * min(gap, 10))
            if distance > max_dist:
                continue
            cosine = float(np.clip(end_vec[old] @ start_vec[new], -1.0, 1.0))
            if cosine < min_cosine:
                continue
            cost = (
                0.45 * (distance / max_dist)
                + 0.50 * (1.0 - cosine)
                + 0.05 * (gap / max(max_gap, 1))
            )
            disjoint_edges[(old, new)] = (cost, gap, distance, cosine)

    if disjoint_edges:
        old_nodes = sorted({old for old, _ in disjoint_edges})
        new_nodes = sorted({new for _, new in disjoint_edges})
        old_idx = {node: row for row, node in enumerate(old_nodes)}
        new_idx = {node: col for col, node in enumerate(new_nodes)}
        costs = np.zeros((len(old_nodes), len(new_nodes)), dtype=np.float64)
        allowed = np.zeros((len(old_nodes), len(new_nodes)), dtype=bool)
        for (old, new), (cost, _, _, _) in disjoint_edges.items():
            r, c = old_idx[old], new_idx[new]
            costs[r, c] = cost
            allowed[r, c] = True
        for r, c in _solve_assignment(costs, allowed).items():
            old, new = old_nodes[r], new_nodes[c]
            cost, gap, distance, cosine = disjoint_edges[(old, new)]
            parents[new] = old
            links.append(
                {
                    "from_id": old,
                    "to_id": new,
                    "kind": "disjoint_stitch",
                    "frame_overlap": 0,
                    "distance_ratio": distance,
                    "gap": gap,
                    "dino_similarity": cosine,
                    "association_cost": cost,
                }
            )
        active_histories, full_vec, start_vec, end_vec = _collapse_groups(
            parents, active_histories, full_vec, start_vec, end_vec
        )

    # Pass 3: high-confidence revisit stitching under significant camera motion.
    if revisit_stitch and use_roi and camera_motion_ratio >= 0.008 and len(active_histories) >= 2:
        revisit_min_cos = (
            float(np.clip(max(0.84, dino_median + 0.5 * max(dino_mad, 0.04)), 0.84, 0.94))
            if dino_median > 0.0
            else 0.86
        )
        obs3 = {identity: sorted(active_histories[identity].items()) for identity in active_histories}
        spans3 = {i: (rows[0][0], rows[-1][0]) for i, rows in obs3.items()}
        areas3 = {i: _median_box_area(rows) for i, rows in obs3.items()}
        revisit_edges: dict[tuple[int, int], tuple[float, int, float]] = {}
        ids3 = sorted(obs3)
        for old in ids3:
            if len(obs3[old]) < 2:
                continue
            _, end_old = spans3[old]
            area_old = areas3[old]
            for new in ids3:
                if new == old or len(obs3[new]) < 2:
                    continue
                start_new, _ = spans3[new]
                gap = start_new - end_old
                if gap <= max_gap:
                    continue
                area_new = areas3[new]
                if area_old > 0 and area_new > 0 and not (0.40 <= area_new / area_old <= 2.5):
                    continue
                cosine = float(np.clip(full_vec[old] @ full_vec[new], -1.0, 1.0))
                if cosine < revisit_min_cos:
                    continue
                revisit_edges[(old, new)] = (1.0 - cosine, gap, cosine)
        if revisit_edges:
            old_nodes = sorted({old for old, _ in revisit_edges})
            new_nodes = sorted({new for _, new in revisit_edges})
            old_idx = {node: row for row, node in enumerate(old_nodes)}
            new_idx = {node: col for col, node in enumerate(new_nodes)}
            costs = np.zeros((len(old_nodes), len(new_nodes)), dtype=np.float64)
            allowed = np.zeros((len(old_nodes), len(new_nodes)), dtype=bool)
            for (old, new), (cost, _, _) in revisit_edges.items():
                r, c = old_idx[old], new_idx[new]
                costs[r, c] = cost
                allowed[r, c] = True
            for r, c in _solve_assignment(costs, allowed).items():
                old, new = old_nodes[r], new_nodes[c]
                cost, gap, cosine = revisit_edges[(old, new)]
                parents[new] = old
                links.append(
                    {
                        "from_id": old,
                        "to_id": new,
                        "kind": "camera_revisit",
                        "frame_overlap": 0,
                        "distance_ratio": 0.0,
                        "gap": gap,
                        "dino_similarity": cosine,
                        "association_cost": cost,
                    }
                )

    mapping = {}
    for identity in sorted(kept):
        root = identity
        while root in parents:
            root = parents[root]
        mapping[identity] = root
    return mapping, links


def finalize_identities(
    frames: list[dict],
    appearance: TrackAppearance | None,
    radius: float,
    *,
    persistence_window: int = 3,
    max_gap: int = 26,
    min_anchor_count: int = 2,
    detector_threshold: float = 0.26,
    semantic_filter: bool = True,
    fallback: FallbackEvidence | None = None,
    revisit_stitch: bool = True,
    camera_motion_ratio: float = 0.0,
    clip_verify: dict | None = None,
) -> dict:
    frame_counts: Counter[int] = Counter()
    full_frame_counts: Counter[int] = Counter()
    for frame in frames:
        confirmed = [point for point in frame["confirmed"] if point["object_id"] is not None]
        frame_counts.update({point["object_id"] for point in confirmed})
        known = {point["object_id"] for point in confirmed if "from_full_frame" in point}
        full = {point["object_id"] for point in confirmed if point.get("from_full_frame")}
        full_frame_counts.update({identity: int(identity in full) for identity in known})
    raw_ids = set(frame_counts)
    tracks = appearance.tracks if appearance is not None else {}
    clip_rejected = set(clip_verify.get("rejected_ids", ())) if clip_verify is not None else set()
    eligible_tracks = {i: t for i, t in tracks.items() if i not in clip_rejected}
    eligible_frame_counts = Counter({i: c for i, c in frame_counts.items() if i not in clip_rejected})
    eligible_full_counts = Counter({i: c for i, c in full_frame_counts.items() if i not in clip_rejected})
    evidence = {}
    if appearance is not None and (semantic_filter or radius > 0) and eligible_tracks:
        evidence = _filter_tracks(
            eligible_tracks,
            eligible_frame_counts,
            persistence_window,
            full_frame_counts=eligible_full_counts,
            min_anchor_count=min_anchor_count,
            detector_threshold=detector_threshold,
        )
    semantic = (
        evidence
        if semantic_filter and evidence
        else {"anchors": [], "rejected_ids": {}, "status": "disabled"}
    )
    fallback_rejected = sorted(
        i for i in raw_ids if fallback is not None and not fallback.supports(tracks.get(i))
    )
    kept = raw_ids.difference(clip_rejected, semantic["rejected_ids"], fallback_rejected)
    mapping, links = _stitch(
        frames,
        kept,
        tracks,
        radius,
        max_gap,
        dino_median=evidence.get("anchor_dino_median", 0.0),
        dino_mad=evidence.get("anchor_dino_mad", 0.0),
        pairwise_median=evidence.get("anchor_pairwise_median", 0.0),
        pairwise_mad=evidence.get("anchor_pairwise_mad", 0.0),
        revisit_stitch=revisit_stitch,
        camera_motion_ratio=camera_motion_ratio,
    )
    summary = {
        "raw_unique_objects": len(raw_ids),
        "semantic": semantic,
        "fallback_rejected_ids": fallback_rejected,
        "links": links,
        "object_id_map": mapping,
        "prediction": len(set(mapping.values())),
    }
    if clip_verify is not None:
        summary["clip_verify"] = clip_verify
    return summary
