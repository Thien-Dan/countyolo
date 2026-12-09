"""CountFast 3-Stage SAM-Free Video Object Counting Pipeline (`sahi-cmc-box-final`)."""

import random
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from video.eval_common import atomic_json
from video.eval_common import frame_paths as select_frame_paths

from .config import CountFastConfig
from .stage1_sahi import detect_sahi_points
from .stage2_tracker import estimate_camera_affines, track_cmc_boxes
from .stage3_identity import (
    CLIPTrackVerifier,
    FallbackEvidence,
    FrozenDINOv2,
    TrackAppearance,
    finalize_identities,
)
from .types import BoxDistanceScale, FramePoints
from .visualize import render_countfast_video

_BASE_CKPT_ALIASES = (
    "checkpoints/OVDQUO_ViT-L14_LVIS.pth",
    "checkpoints/ovdquo_vitl14_lvis.pth",
)


def _resolve_checkpoint(path_str: str, aliases: tuple[str, ...] = ()) -> Path:
    candidate = Path(path_str).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    for alias in aliases:
        alt = Path(alias).expanduser()
        if alt.is_file():
            return alt.resolve()
    raise FileNotFoundError(
        f"Missing checkpoint: {path_str}. Set via CLI flag or env var (see README.md)."
    )


def _resolve_clip_source(clip_checkpoint: str) -> str:
    if clip_checkpoint.strip():
        path = Path(clip_checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Missing CLIP checkpoint: {clip_checkpoint}")
        return str(path.resolve())
    default_local = Path("checkpoints/eva02_clip_l14_336.safetensors")
    if default_local.is_file():
        return str(default_local.resolve())
    return "merged2b_s6b_b61k"


def _seed_all(seed: int, device_str: str) -> Any:
    import torch

    device = torch.device(device_str)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {device_str!r} but CUDA is unavailable.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return device


def _sync(device: Any) -> None:
    if getattr(device, "type", "") == "cuda":
        import torch

        torch.cuda.synchronize(device)


def _extract_video_frames(
    video_path: Path, out_dir: Path, target_fps: float = 0.0, downsample_factor: float = 1.0
) -> tuple[list[Path], float]:
    """Decode frames from an MP4/AVI file into `out_dir` and return (frame_paths, effective_stride)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if target_fps > 0.0 and native_fps > target_fps:
        stride = max(1.0, native_fps / target_fps)
    elif downsample_factor > 1.0:
        stride = float(downsample_factor)
    else:
        stride = 1.0

    saved: list[Path] = []
    frame_idx = 0
    next_capture = 0.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx + 1e-6 >= next_capture:
                out_path = out_dir / f"{len(saved):06d}.jpg"
                cv2.imwrite(str(out_path), bgr)
                saved.append(out_path)
                next_capture += stride
            frame_idx += 1
    finally:
        cap.release()
    if not saved:
        raise ValueError(f"No frames decoded from video: {video_path}")
    return saved, stride


class ModelPool:
    """Cache heavy models on CPU between stages and videos to keep GPU VRAM low."""

    def __init__(self, cfg: CountFastConfig) -> None:
        self.cfg = cfg
        self._models: dict[str, Any] = {}

    def get_detector(self, device: Any) -> Any:
        if "detector" not in self._models:
            from models.ov_dquo_video_detector import OVDQUOV2Detector

            base_ckpt = _resolve_checkpoint(self.cfg.base_checkpoint, _BASE_CKPT_ALIASES)
            tuned_ckpt = _resolve_checkpoint(self.cfg.checkpoint)
            det = OVDQUOV2Detector(
                variant="vitl14",
                base_checkpoint_path=str(base_ckpt),
                tuned_checkpoint_path=str(tuned_ckpt),
                resolution=self.cfg.resolution,
                device=str(device),
            )
            det.cfg["open_clip_pretrained"] = _resolve_clip_source(self.cfg.clip_checkpoint)
            self._models["detector"] = det
        det = self._models["detector"].to(device)
        return det

    def get_dinov2(self, device: Any) -> FrozenDINOv2:
        if "dinov2" not in self._models:
            self._models["dinov2"] = FrozenDINOv2(self.cfg.dinov2_model, self.cfg.dinov2_revision)
        return self._models["dinov2"].to(device)

    def get_clip_verifier(self, device: Any) -> CLIPTrackVerifier:
        if "clip" not in self._models:
            source = _resolve_clip_source(self.cfg.clip_checkpoint)
            self._models["clip"] = CLIPTrackVerifier(pretrained=source, device=device)
        return self._models["clip"].to(device)

    def park(self, name: str) -> None:
        if name not in self._models:
            return
        model = self._models[name]
        if name == "detector" and hasattr(model, "_text_cache"):
            model._text_cache.clear()
        model.to("cpu")

    def park_all(self) -> None:
        for name in list(self._models):
            self.park(name)


def _coordinates(points: FramePoints) -> list[dict]:
    entries = [
        {"xy": xy.tolist(), "box_wh": wh.tolist(), "score": float(score)}
        for xy, wh, score in zip(
            points.xy,
            points.box_wh if points.box_wh is not None else np.zeros_like(points.xy),
            points.scores if points.scores is not None else np.ones(len(points.xy), dtype=np.float32),
        )
    ]
    if points.from_full_frame is not None:
        for entry, flag in zip(entries, points.from_full_frame):
            entry["from_full_frame"] = bool(flag)
    return entries


def _detect_video(
    frame_paths: list[Path],
    prompt: str,
    detector: Any,
    cfg: CountFastConfig,
    threshold: float,
    *,
    high_threshold: float | None = None,
    cancel_check: Any = None,
    progress_cb: Any = None,
) -> tuple[list[FramePoints], list[dict]]:
    points_by_frame, details_by_frame = [], []
    for idx, path in enumerate(frame_paths):
        if cancel_check is not None:
            cancel_check()
        with Image.open(path) as source:
            rgb = source.convert("RGB")
            pts, det_info = detect_sahi_points(
                rgb,
                prompt,
                detector,
                threshold,
                use_sahi=cfg.use_sahi,
                grid=cfg.sahi_grid,
                overlap=cfg.sahi_overlap,
                nms_iou=cfg.nms_iou,
                merge=True,
                high_threshold=high_threshold,
            )
        points_by_frame.append(pts)
        details_by_frame.append(det_info)
        if progress_cb is not None:
            progress_cb((idx + 1) / max(len(frame_paths), 1))
        if idx == 0 or (idx + 1) % 20 == 0 or idx + 1 == len(frame_paths):
            print(f"Stage 1 (OV-DQUO v2) | frames {idx + 1}/{len(frame_paths)}", flush=True)
    return points_by_frame, details_by_frame


def run_countfast_video(
    prompt: str,
    cfg: CountFastConfig,
    *,
    frames_dir: Path | None = None,
    video_path: Path | None = None,
    frame_paths: list[Path] | None = None,
    output_dir: Path | None = None,
    downsample_factor: float = 1.0,
    target_fps: float = 0.0,
    convert_to_rgb: bool = False,
    save_video: bool = False,
    gt: int | None = None,
    model_pool: ModelPool | None = None,
    cancel_check: Any = None,
    progress_cb: Any = None,
) -> dict:
    """Execute CountFast (Stage 1 SAHI -> Stage 2 CMC-Box -> Stage 3 CLIP/DINOv2/Stitch) on one video."""
    import torch

    del convert_to_rgb  # All frames are normalized to RGB in _detect_video and appearance crops.
    clean_prompt = str(prompt).strip()
    if not clean_prompt:
        raise ValueError("prompt must be nonempty")
    cfg.validate()

    started = time.perf_counter()
    device = _seed_all(cfg.seed, cfg.device)
    own_pool = model_pool is None
    pool = ModelPool(cfg) if own_pool else model_pool
    out_path = Path(output_dir).resolve() if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    times: dict[str, float] = {}
    with ExitStack() as stack, torch.inference_mode(False), torch.no_grad():
        stack.callback(pool.park_all)

        if frame_paths is not None:
            resolved_frames = [Path(p) for p in frame_paths]
            stride = float(downsample_factor)
        elif frames_dir is not None:
            resolved_frames = [Path(p) for p in select_frame_paths(Path(frames_dir), downsample_factor)]
            stride = float(downsample_factor)
        elif video_path is not None:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="countfast_")))
            resolved_frames, stride = _extract_video_frames(
                Path(video_path), tmp_dir, target_fps=target_fps, downsample_factor=downsample_factor
            )
        else:
            raise ValueError("Provide one of frame_paths, frames_dir, or video_path")

        with Image.open(resolved_frames[0]) as first:
            size_wh = first.size
        distance_scale = BoxDistanceScale(size_wh[0], stride)

        # Stage 1: OV-DQUO v2 + 2x2 SAHI with dual-band isolation and adaptive fallback.
        detector = pool.get_detector(device)
        _sync(device)
        t0 = time.perf_counter()
        low_thresh = min(cfg.threshold, cfg.low_score_threshold)
        raw_frames, detection_data = _detect_video(
            resolved_frames,
            clean_prompt,
            detector,
            cfg,
            low_thresh,
            high_threshold=cfg.threshold if low_thresh < cfg.threshold else None,
            cancel_check=cancel_check,
            progress_cb=(lambda f: progress_cb(0.05 + 0.70 * f)) if progress_cb else None,
        )
        n_frames = max(1, len(raw_frames))
        coverage = (
            sum(bool(fr.scores is not None and (fr.scores >= cfg.threshold).any()) for fr in raw_frames)
            / n_frames
        )
        high_boxes = sum(
            int((fr.scores >= cfg.threshold).sum()) if fr.scores is not None else len(fr.xy)
            for fr in raw_frames
        )
        total_boxes = sum(len(fr.xy) for fr in raw_frames)
        low_boxes = total_boxes - high_boxes
        high_box_ratio = high_boxes / total_boxes if total_boxes > 0 else 0.0
        low_per_frame = low_boxes / n_frames
        sub_threshold_dominated = (
            cfg.fallback_max_high_ratio > 0.0
            and total_boxes > 0
            and high_box_ratio <= cfg.fallback_max_high_ratio
            and low_per_frame >= cfg.fallback_min_low_per_frame
        )
        detector_evidence = {
            "regular_threshold": cfg.threshold,
            "regular_frame_coverage": coverage,
            "high_box_ratio": high_box_ratio,
            "low_boxes_per_frame": low_per_frame,
            "fallback_used": False,
            "effective_threshold": cfg.threshold,
            "low_score_threshold": low_thresh,
        }
        stage2_high = cfg.threshold
        stage2_low: float | None = low_thresh if low_thresh < cfg.threshold else None
        fallback: FallbackEvidence | None = None
        if (
            len(resolved_frames) > 1
            and cfg.fallback_detector_floor < cfg.threshold
            and (
                (cfg.fallback_max_frame_coverage > 0.0 and coverage <= cfg.fallback_max_frame_coverage)
                or sub_threshold_dominated
            )
        ):
            fallback = FallbackEvidence(cfg.threshold, max(2, cfg.window), cfg.fallback_min_cosine)
            detector_evidence.update(fallback_used=True, effective_threshold=cfg.fallback_detector_floor)
            stage2_high = cfg.fallback_detector_floor
            stage2_low = None
            if cfg.fallback_detector_floor < low_thresh:
                print(
                    f"Stage 1 | fallback threshold={cfg.fallback_detector_floor:g}"
                    f" | coverage={coverage:.1%} | high_box_ratio={high_box_ratio:.1%}",
                    flush=True,
                )
                raw_frames, detection_data = _detect_video(
                    resolved_frames, clean_prompt, detector, cfg, cfg.fallback_detector_floor,
                    cancel_check=cancel_check,
                )
        _sync(device)
        times["stage1"] = time.perf_counter() - t0
        pool.park("detector")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Stage 2: Online CMC-Box Tracker.
        if cancel_check is not None:
            cancel_check()
        if progress_cb is not None:
            progress_cb(0.80)
        t0 = time.perf_counter()
        window = 1 if len(resolved_frames) == 1 else cfg.window
        affines, camera_motion_ratio = estimate_camera_affines(
            resolved_frames, size_wh, enabled=cfg.cmc_enabled
        )
        confirmed, cmc_stats = track_cmc_boxes(
            raw_frames,
            window,
            cfg.max_distance,
            high_threshold=stage2_high,
            low_threshold=stage2_low,
            max_age=cfg.max_age,
            distance_scale=distance_scale,
            affines=affines,
        )
        times["stage2"] = time.perf_counter() - t0
        print(
            f"Stage 2 (CMC-Box) | tracks={cmc_stats['confirmed_tracks']}"
            f" | low_recoveries={cmc_stats['low_score_recoveries']}"
            f" | cam_motion={camera_motion_ratio:.4f}",
            flush=True,
        )

        # Build tracklet records for Stage 3 + serialization.
        seen_ids: set[int] = set()
        records = []
        for idx, (raw, stable) in enumerate(zip(raw_frames, confirmed)):
            confirmed_entries = []
            new_ids = []
            for pt_dict, tid in zip(_coordinates(stable.points), stable.trajectory_ids):
                tid_int = int(tid)
                pt_dict["trajectory_id"] = tid_int
                pt_dict["object_id"] = tid_int
                confirmed_entries.append(pt_dict)
                if tid_int not in seen_ids:
                    seen_ids.add(tid_int)
                    new_ids.append(tid_int)
            records.append(
                {
                    "frame_index": idx,
                    "proposals": _coordinates(raw),
                    "confirmed": confirmed_entries,
                    "new_ids": new_ids,
                    **detection_data[idx],
                }
            )

        # Stage 3: Sparse ROI-DINOv2 + Zero-Shot CLIP Verification + Global Stitching.
        if cancel_check is not None:
            cancel_check()
        if progress_cb is not None:
            progress_cb(0.90)
        t0 = time.perf_counter()
        has_tracks = any(len(item.trajectory_ids) for item in confirmed)
        appearance: TrackAppearance | None = None
        if has_tracks and (cfg.semantic_filter or fallback is not None or cfg.stitch_distance_ratio > 0.0):
            dino = pool.get_dinov2(device)
            appearance = TrackAppearance(dino, device)
            try:
                appearance.refine_with_crops(records, resolved_frames, size_wh)
            finally:
                pool.park("dinov2")

        clip_report: dict | None = None
        if has_tracks and cfg.clip_verify:
            verifier = pool.get_clip_verifier(device)
            try:
                clip_report = verifier.verify_tracks(
                    records,
                    resolved_frames,
                    clean_prompt,
                    neg_floor=cfg.clip_verify_neg_floor,
                    min_margin=cfg.clip_verify_margin,
                )
            finally:
                pool.park("clip")
            print(
                f"Stage 3 (CLIP Verify) | rejected={len(clip_report['rejected_ids'])}/{len(clip_report['pos_scores'])}",
                flush=True,
            )

        summary = finalize_identities(
            records,
            appearance,
            cfg.stitch_distance_ratio,
            persistence_window=window,
            max_gap=min(36, max(24, 2 * (cfg.max_age + 1))),
            min_anchor_count=cfg.min_anchor_count,
            detector_threshold=cfg.threshold,
            semantic_filter=cfg.semantic_filter,
            fallback=fallback,
            revisit_stitch=cfg.revisit_stitch,
            camera_motion_ratio=camera_motion_ratio,
            clip_verify=clip_report,
        )
        _sync(device)
        times["stage3"] = time.perf_counter() - t0
        prediction = int(summary["prediction"])
        print(
            f"Stage 3 (Consolidation) | raw_IDs={summary['raw_unique_objects']} | final_count={prediction}",
            flush=True,
        )

        payload = {
            "coordinate_space": "source_pixels_xy",
            "size_wh": list(size_wh),
            "frame_paths": [str(p) for p in resolved_frames],
            "frames": records,
            "identity": summary,
        }
        vis_file = None
        if out_path is not None:
            atomic_json(out_path / "points.json", payload)
            if save_video:
                vis_file = str(
                    render_countfast_video(
                        resolved_frames,
                        payload,
                        out_path / "visualization.mp4",
                        prompt=clean_prompt,
                        gt=gt,
                    )
                )

    times["total"] = time.perf_counter() - started
    if progress_cb is not None:
        progress_cb(0.98)
    result = {
        "pipeline": "countfast",
        "backend": "ov_dquo_v2_cmc_box",
        "prediction": prediction,
        "prompt": clean_prompt,
        "frames": len(resolved_frames),
        "association_stride": float(stride),
        "seconds": times,
        "detector_evidence": detector_evidence,
        "cmc_stats": cmc_stats,
        "camera_motion_ratio": camera_motion_ratio,
        "identity": summary,
        "config": cfg.to_dict(),
        "visualization_video": vis_file,
    }
    if out_path is not None:
        atomic_json(out_path / "result.json", result)
    print(f"CountFast done | unique_count={prediction} | total={times['total']:.2f}s", flush=True)
    return result
