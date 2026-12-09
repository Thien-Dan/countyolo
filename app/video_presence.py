"""General demo-layer CLIP presence gate for video counting using standard open-vocabulary references."""

import gc
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ("a photo of {}.", "a photo of many {}.", "a close-up photo of {}.")


def _same_name(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def _normalize_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0.0)
    out = np.zeros_like(mat, dtype=np.float64)
    out[valid] = mat[valid] / norms[valid]
    return out, valid


def score_presence_embeddings(
    image_feats: np.ndarray,
    prompt_feat: np.ndarray,
    vocab_feats: np.ndarray,
    vocab_names: list[str] | tuple[str, ...],
    prompt: str,
    *,
    scale: float = 50.0,
    syn_thr: float = 0.85,
    top_k: int = 3,
    thr: float = 0.005,
) -> dict:
    """Compute softmax presence score for `prompt` against a large reference vocabulary."""
    img_u, valid_img = _normalize_rows(image_feats)
    img_u = img_u[valid_img]
    p_u, valid_p = _normalize_rows(prompt_feat)
    if len(img_u) == 0 or not valid_p[0]:
        return {"present": False, "score": 0.0, "max_prob": 0.0, "thr": float(thr), "top_vocab": []}

    v_u, valid_v = _normalize_rows(vocab_feats)
    names = list(vocab_names)
    text_sims = v_u @ p_u[0]
    keep = np.array(
        [
            bool(valid_v[i]) and not _same_name(names[i], prompt) and float(text_sims[i]) < syn_thr
            for i in range(len(names))
        ],
        dtype=bool,
    )
    active_vocab = v_u[keep]
    targets = np.vstack([p_u[0:1], active_vocab]) if len(active_vocab) > 0 else p_u[0:1]

    logits = float(scale) * (img_u @ targets.T)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    prompt_probs = exp[:, 0] / np.maximum(exp.sum(axis=1), 1e-12)

    k = min(max(1, int(top_k)), len(prompt_probs))
    score = float(np.sort(prompt_probs)[-k:].mean())
    max_prob = float(prompt_probs.max())

    top_vocab: list[str] = []
    if len(v_u) > 0 and np.any(valid_v):
        vocab_max_sims = np.where(valid_v, (img_u @ v_u.T).max(axis=0), -np.inf)
        top_idx = np.argsort(-vocab_max_sims, kind="stable")[:3]
        top_vocab = [names[i] for i in top_idx if np.isfinite(vocab_max_sims[i])]

    return {
        "present": bool(score >= thr),
        "score": score,
        "max_prob": max_prob,
        "thr": float(thr),
        "top_vocab": top_vocab,
    }


def load_reference_vocab() -> list[str]:
    """Load the standard ~1,400-class reference vocabulary (FSC-147 + COCO + LVIS + Objects365)."""
    from utils.clip_verify import default_vocab, lvis_names, o365_names

    names = list(default_vocab())
    for extra_fn in (lvis_names, o365_names):
        try:
            names.extend(extra_fn())
        except Exception:
            pass
    return list(dict.fromkeys(n.lower().strip() for n in names if n and n.strip()))


def _sample_video_views(frames: list, max_frames: int = 4, overlap: float = 0.15) -> list[Image.Image]:
    """Sample evenly spaced frames plus 2x2 and 3x3 overlapping tiles for small-object CLIP visibility."""
    if not frames:
        return []
    indices = np.linspace(0, len(frames) - 1, min(max_frames, len(frames)), dtype=int)
    views: list[Image.Image] = []
    for idx in indices:
        frame = frames[int(idx)]
        if isinstance(frame, (str, Path)):
            with Image.open(frame) as img:
                rgb = img.convert("RGB")
        else:
            rgb = frame.convert("RGB")
        views.append(rgb)
        w, h = rgb.size
        for grid, min_dim in ((2, 32), (3, 64)):
            if w >= min_dim and h >= min_dim:
                cw = max(1, min(w, int(round(w * (1.0 / grid + overlap / grid)))))
                ch = max(1, min(h, int(round(h * (1.0 / grid + overlap / grid)))))
                xs = [int(round(x)) for x in np.linspace(0, max(0, w - cw), grid)]
                ys = [int(round(y)) for y in np.linspace(0, max(0, h - ch), grid)]
                for y0 in ys:
                    for x0 in xs:
                        views.append(rgb.crop((x0, y0, x0 + cw, y0 + ch)))
    return views


class VideoClipPresenceChecker:
    """Zero-shot EVA02-CLIP presence gate comparing the query prompt against standard object vocabularies."""

    def __init__(self, cache_path: Path | None = None) -> None:
        import open_clip
        from app.video_ui import CLIP_CKPT

        pretrained = str(CLIP_CKPT) if CLIP_CKPT.is_file() else "merged2b_s6b_b61k"
        model, _, preprocess = open_clip.create_model_and_transforms("EVA02-L-14-336", pretrained=pretrained)
        model.requires_grad_(False).eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer("EVA02-L-14-336")
        self.cache_path = cache_path or (ROOT / "outputs" / "eva02_clip_vocab_cache.pt")
        self.vocab_names = load_reference_vocab()
        self._txt_cpu: dict = {}
        self._vocab_feats: np.ndarray | None = None

    def _encode_texts(self, names: list[str], device) -> np.ndarray:
        import torch
        from torch.nn import functional as F

        if not self._txt_cpu and self.cache_path.is_file():
            loaded = torch.load(self.cache_path, map_location="cpu")
            if isinstance(loaded, dict):
                self._txt_cpu.update({str(k): v.cpu().float() for k, v in loaded.items()})

        missing = [n for n in dict.fromkeys(names) if n not in self._txt_cpu]
        if missing:
            dev_type = getattr(device, "type", "cpu")
            use_amp = dev_type == "cuda"
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.no_grad():
                for i in range(0, len(missing), 128):
                    chunk = missing[i : i + 128]
                    toks = self.tokenizer([tpl.format(n) for n in chunk for tpl in TEMPLATES]).to(device)
                    with torch.autocast(dev_type, enabled=use_amp, dtype=amp_dtype):
                        feats = F.normalize(self.model.encode_text(toks).float(), dim=-1)
                    feats = feats.view(len(chunk), len(TEMPLATES), -1)
                    mean_feats = F.normalize(feats.mean(dim=1), dim=-1).cpu()
                    for name, vec in zip(chunk, mean_feats):
                        self._txt_cpu[name] = vec
            if len(missing) > 8:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self._txt_cpu, self.cache_path)

        return np.stack([self._txt_cpu[n].numpy() for n in names], axis=0)

    def check(
        self, frames: list, prompt: str, device, *, thr: float = 0.005, scale: float = 50.0, syn_thr: float = 0.85,
        cancel_check=None,
    ) -> dict:
        import torch
        from torch.nn import functional as F

        if cancel_check is not None:
            cancel_check()
        clean_prompt = str(prompt).strip().lower() or "object"
        views = _sample_video_views(frames)
        if not views:
            return {"present": False, "score": 0.0, "max_prob": 0.0, "thr": float(thr), "top_vocab": []}

        run_device = torch.device(device)
        dev_type = run_device.type
        use_amp = dev_type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        self.model.to(run_device)
        try:
            if cancel_check is not None:
                cancel_check()
            if self._vocab_feats is None:
                self._vocab_feats = self._encode_texts(self.vocab_names, run_device)
            prompt_feat = self._encode_texts([clean_prompt], run_device)[0]

            if cancel_check is not None:
                cancel_check()
            view_tensors = [self.preprocess(v) for v in views]
            img_chunks = []
            with torch.no_grad():
                for start in range(0, len(view_tensors), 32):
                    if cancel_check is not None:
                        cancel_check()
                    batch = torch.stack(view_tensors[start : start + 32], dim=0).to(run_device)
                    with torch.autocast(dev_type, enabled=use_amp, dtype=amp_dtype):
                        feats = F.normalize(self.model.encode_image(batch).float(), dim=-1).cpu().numpy()
                    img_chunks.append(feats)
            image_feats = np.concatenate(img_chunks, axis=0)
        finally:
            self.model.to("cpu")
            gc.collect()
            if dev_type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        report = score_presence_embeddings(
            image_feats,
            prompt_feat,
            self._vocab_feats,
            self.vocab_names,
            clean_prompt,
            scale=scale,
            syn_thr=syn_thr,
            thr=thr,
        )
        print(
            f"[VideoCLIPVerify] prompt={clean_prompt!r} | score={report['score']:.4f} "
            f"| max={report['max_prob']:.4f} | thr={report['thr']:.4f} "
            f"| present={report['present']} | top_vocab={report['top_vocab']}",
            flush=True,
        )
        return report


def _square_context_crop(rgb: Image.Image, xy: list[float], box_wh: list[float], *, pad_scale: float = 1.35) -> Image.Image | None:
    img_w, img_h = rgb.size
    if img_w <= 0 or img_h <= 0:
        return None
    cx, cy = float(xy[0]), float(xy[1])
    bw, bh = max(float(box_wh[0]), 1.0), max(float(box_wh[1]), 1.0)
    side = min(float(min(img_w, img_h)), max(16.0, pad_scale * max(bw, bh)))
    x1 = max(0, min(round(cx - 0.5 * side), max(0, img_w - round(side))))
    y1 = max(0, min(round(cy - 0.5 * side), max(0, img_h - round(side))))
    x2 = min(img_w, x1 + max(4, round(side)))
    y2 = min(img_h, y1 + max(4, round(side)))
    if x2 <= x1 or y2 <= y1:
        return None
    return rgb.crop((x1, y1, x2, y2))


def collect_track_crop_requests(
    frame_paths: list[Path],
    payload: dict,
    *,
    max_crops_per_track: int = 3,
) -> tuple[dict[int, list[int]], list[tuple[int, int, list[float], list[float]]]]:
    """Collect up to `max_crops_per_track` `(final_id, fidx, xy, box_wh)` entries across all frames."""
    identity_info = payload.get("identity") or {}
    id_map = {int(k): int(v) for k, v in identity_info.get("object_id_map", {}).items()}
    clip_rej = {int(k) for k in (identity_info.get("clip_verify") or {}).get("rejected_ids", {})}
    sem_rej = {int(k) for k in (identity_info.get("semantic") or {}).get("rejected_ids", {})}
    fb_rej = {int(k) for k in identity_info.get("fallback_rejected_ids", ())}
    rejected = clip_rej | sem_rej | fb_rej

    raw_by_final: dict[int, list[int]] = {}
    for raw_id, final_id in id_map.items():
        if raw_id not in rejected:
            raw_by_final.setdefault(final_id, []).append(raw_id)

    obs_by_final: dict[int, dict[int, tuple[float, list[float], list[float]]]] = {}
    for frame in payload.get("frames", []):
        fidx = int(frame.get("frame_index", -1))
        if fidx < 0 or fidx >= len(frame_paths):
            continue
        for pt in frame.get("confirmed", ()):
            raw_id = pt.get("object_id")
            if raw_id is None:
                continue
            raw_id = int(raw_id)
            if raw_id in rejected or raw_id not in id_map:
                continue
            final_id = id_map[raw_id]
            xy = pt.get("xy")
            box_wh = pt.get("box_wh") or [20.0, 20.0]
            if xy is None or float(box_wh[0]) <= 0.0 or float(box_wh[1]) <= 0.0:
                continue
            score = float(pt.get("score", 0.0))
            row = obs_by_final.setdefault(final_id, {})
            if fidx not in row or score > row[fidx][0]:
                row[fidx] = (score, [float(xy[0]), float(xy[1])], [float(box_wh[0]), float(box_wh[1])])

    requests: list[tuple[int, int, list[float], list[float]]] = []
    for final_id, obs in sorted(obs_by_final.items()):
        items = sorted(obs.items())
        if len(items) <= max_crops_per_track:
            chosen = items
        else:
            best_pos = max(range(len(items)), key=lambda i: (items[i][1][0], -items[i][0]))
            picks = sorted({0, best_pos, len(items) - 1})
            if len(picks) < max_crops_per_track:
                for pos in np.linspace(0, len(items) - 1, max_crops_per_track, dtype=int).tolist():
                    if pos not in picks and len(picks) < max_crops_per_track:
                        picks.append(pos)
                picks.sort()
            chosen = [items[i] for i in picks[:max_crops_per_track]]
        for fidx, (_, xy, box_wh) in chosen:
            requests.append((final_id, fidx, xy, box_wh))
    return raw_by_final, requests


def filter_countfast_fallback_tracks(
    frame_paths: list[Path],
    payload: dict,
    prompt: str,
    device,
    *,
    thr: float = 0.005,
    scale: float = 50.0,
    syn_thr: float = 0.85,
    cancel_check=None,
) -> int:
    """Verify CountFast fallback tracks on their actual frame crops across the full video."""
    import torch
    from torch.nn import functional as F

    if cancel_check is not None:
        cancel_check()
    raw_by_final, requests = collect_track_crop_requests(frame_paths, payload)
    identity_info = payload.setdefault("identity", {})
    if not requests:
        return int(identity_info.get("prediction", 0))

    by_frame: dict[int, list[tuple[int, list[float], list[float]]]] = {}
    for final_id, fidx, xy, box_wh in requests:
        by_frame.setdefault(fidx, []).append((final_id, xy, box_wh))

    checker = VideoClipPresenceChecker()
    try:
        crop_tensors: list[tuple[int, object]] = []
        for fidx in sorted(by_frame):
            if cancel_check is not None:
                cancel_check()
            with Image.open(frame_paths[fidx]) as img:
                rgb = img.convert("RGB")
                for final_id, xy, box_wh in by_frame[fidx]:
                    crop = _square_context_crop(rgb, xy, box_wh)
                    if crop is not None:
                        crop_tensors.append((final_id, checker.preprocess(crop)))

        if not crop_tensors:
            return int(identity_info.get("prediction", 0))

        clean_prompt = str(prompt).strip().lower() or "object"
        run_device = torch.device(device)
        dev_type = run_device.type
        use_amp = dev_type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        checker.model.to(run_device)
        per_track: dict[int, list[np.ndarray]] = {}
        try:
            if checker._vocab_feats is None:
                checker._vocab_feats = checker._encode_texts(checker.vocab_names, run_device)
            prompt_feat = checker._encode_texts([clean_prompt], run_device)[0]

            with torch.no_grad():
                for start in range(0, len(crop_tensors), 32):
                    if cancel_check is not None:
                        cancel_check()
                    chunk = crop_tensors[start : start + 32]
                    batch = torch.stack([item[1] for item in chunk], dim=0).to(run_device)
                    with torch.autocast(dev_type, enabled=use_amp, dtype=amp_dtype):
                        feats = F.normalize(checker.model.encode_image(batch).float(), dim=-1).cpu().numpy()
                    for (final_id, _), vec in zip(chunk, feats):
                        per_track.setdefault(final_id, []).append(vec)
        finally:
            checker.model.to("cpu")

        clip_verify = identity_info.setdefault("clip_verify", {})
        rejected_ids = clip_verify.setdefault("rejected_ids", {})
        raw_map = identity_info.setdefault("object_id_map", {})
        rej_final = 0
        for final_id, vecs in sorted(per_track.items()):
            report = score_presence_embeddings(
                np.stack(vecs, axis=0),
                prompt_feat,
                checker._vocab_feats,
                checker.vocab_names,
                clean_prompt,
                scale=scale,
                syn_thr=syn_thr,
                thr=thr,
            )
            if not report["present"]:
                rej_final += 1
                for raw_id in raw_by_final.get(final_id, ()):
                    rejected_ids[str(raw_id)] = ["fallback_wrong_class"]
                    raw_map.pop(str(raw_id), None)
                    raw_map.pop(raw_id, None)

        new_pred = len({int(v) for v in raw_map.values()})
        identity_info["prediction"] = new_pred
        print(
            f"[CountFastFallbackVerify] prompt={clean_prompt!r} | rejected={rej_final}/{len(per_track)} "
            f"| final_count={new_pred}",
            flush=True,
        )
        return new_pred
    finally:
        del checker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_video_presence(frames: list, prompt: str, device, *, thr: float = 0.005, cancel_check=None) -> dict:
    """Run the demo-layer video CLIP presence check without holding the model in RAM between runs."""
    checker = VideoClipPresenceChecker()
    try:
        return checker.check(frames, prompt, device, thr=thr, cancel_check=cancel_check)
    finally:
        del checker
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
