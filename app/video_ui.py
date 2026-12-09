"""UI adapters for the three reported video methods; algorithms stay in their backends."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = Path("/mnt/hdd2/trung/projects/new_users/Nghia/countvideo/checkpoints")
CHECKPOINT_DIR = Path(os.environ.get("COUNTING_CHECKPOINT_DIR", str(DEFAULT_CHECKPOINT_DIR))).expanduser()
CHECKPOINT_DIRS = (CHECKPOINT_DIR, ROOT / "checkpoints")


class RunCancelledError(RuntimeError):
    """Raised when the user stops an in-progress demo run."""


CANCEL_EVENT = threading.Event()


def check_cancelled(cancel_event=None):
    event = CANCEL_EVENT if cancel_event is None else cancel_event
    if event is not None and event.is_set():
        raise RunCancelledError("Đã dừng bởi người dùng.")


def _video_fourcc(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return ""
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()


def _find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_browser_mp4(path, *, in_place=True):
    """Ensure MP4 uses a browser-playable H.264 stream so Gradio previews without warnings or errors."""
    src = Path(path)
    if not src.is_file():
        return str(path)
    if src.suffix.lower() == ".mp4" and _video_fourcc(src) in {"avc1", "h264", "x264", "av01", "vp09", "vp90"}:
        return str(src)
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return str(src)
    dst = src.with_name(f"{src.stem}_h264.mp4") if in_place else (
        Path(tempfile.mkdtemp(prefix="counting_upload_")) / f"{src.stem}_h264.mp4"
    )
    crf = "20" if in_place else "12"
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(src),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", crf,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(dst),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
        if in_place:
            os.replace(dst, src)
            return str(src)
        return str(dst)
    if dst.is_file():
        dst.unlink()
    return str(src)


def resolve_checkpoint(*names):
    for directory in CHECKPOINT_DIRS:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return CHECKPOINT_DIR / names[0]


METHODS = ["CountYOLO + SAM 2.1", "OV-DQUO v2 + SAM 2.1", "OV-DQUO v2 + ByteTrack"]
EXNOISE = resolve_checkpoint("density_head_best_vit_exnoise.pth")
OV_BASE = resolve_checkpoint("OVDQUO_ViT-L14_LVIS.pth", "ovdquo_vitl14_lvis.pth")
OV_TUNED = resolve_checkpoint("ov_dquo_v2_vitl14_mm_ep12_fullval10.85.pth")
SAM2_CKPT = resolve_checkpoint("sam2.1_hiera_large.pt")
CLIP_CKPT = resolve_checkpoint("eva02_clip_l14_336.safetensors")


def load_countyolo(checkpoint, device):
    from models.density_yolo import DensityYOLOWorld

    weights = resolve_checkpoint("yolov8s-world.pt")
    if not weights.is_file():
        weights = ROOT / "yolov8s-world.pt"
    model = DensityYOLOWorld(str(weights) if weights.is_file() else weights.name)
    model.load_head(checkpoint, map_location="cpu")
    model.to(device).eval_mode()
    return model


def load_detector(device):
    from models.ov_dquo_video_detector import load_ov_dquo_video_detector

    base = OV_BASE if OV_BASE.is_file() else resolve_checkpoint("OVDQUO_ViT-L14_LVIS.pth", "ovdquo_vitl14_lvis.pth")
    return load_ov_dquo_video_detector(str(base), str(OV_TUNED), device=str(device))


def load_frames(video, frame_dir, fps, limit, *, save_to=None, cancel_event=None):
    """Sample uploaded videos once; directory inputs retain their supplied frame sequence."""
    if frame_dir:
        folder = Path(frame_dir).expanduser()
        if not folder.is_dir():
            raise ValueError(f"Không tìm thấy thư mục frame: {folder}")
        from video.frame_input import resolve_input
        return resolve_input(folder, text="object", max_frames=limit)[1]
    if not video:
        raise ValueError("Tải video lên hoặc nhập thư mục frame.")
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError("Không mở được video.")
        native = cap.get(cv2.CAP_PROP_FPS) or 25.0
        next_time = 0.0
        index = 0
        while not limit or len(frames) < limit:
            check_cancelled(cancel_event)
            ok, frame = cap.read()
            if not ok:
                break
            if index / native + 1e-9 >= next_time:
                if save_to is None:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                else:
                    path = save_to / f"{len(frames):06d}.png"
                    encoded, data = cv2.imencode(".png", frame)
                    if not encoded:
                        raise RuntimeError("Could not save a sampled video frame.")
                    path.write_bytes(data.tobytes())
                    frames.append(path)
                next_time += 1.0 / min(float(fps), native)
            index += 1
    finally:
        cap.release()
    return frames


def prepare_video(video, frame_dir, text, fps, max_frames, *, save_to=None, cancel_event=None):
    if not text.strip():
        raise ValueError("Cần tên vật cần đếm.")
    if fps <= 0 or int(max_frames) < 0:
        raise ValueError("FPS phải > 0; số frame tối đa phải >= 0.")
    frames = load_frames(video, frame_dir, fps, int(max_frames), save_to=save_to, cancel_event=cancel_event)
    if not frames:
        raise ValueError("No frames to process.")
    association_stride = 1.0
    if video and not frame_dir:
        capture = cv2.VideoCapture(str(video))
        try:
            native_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            association_stride = max(1.0, native_fps / float(fps))
        finally:
            capture.release()
    return frames, association_stride


def build_empty_video_result(method, frames, text, fps, presence_info, *, elapsed_seconds=0.0):
    """Write a clean 0-count output bundle when the demo CLIP presence gate rejects an absent class."""
    from matplotlib.figure import Figure
    from video.eval_common import atomic_json

    folder = Path(tempfile.mkdtemp(prefix="counting_ui_"))
    output_video = folder / "tracks.mp4"
    writer = None
    try:
        for frame in frames:
            if isinstance(frame, (str, Path)):
                with Image.open(frame) as img:
                    rgb = img.convert("RGB")
            else:
                rgb = frame.convert("RGB")
            canvas = np.array(rgb)
            height, width = canvas.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Không tạo được video minh họa.")
            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()

    output_video = Path(ensure_browser_mp4(output_video, in_place=True))
    elapsed = round(float(elapsed_seconds), 2)
    result = {
        "count": 0,
        "prediction": 0,
        "stitched_count": 0,
        "frame_counts": [0] * len(frames),
        "sec": elapsed,
        "ui_infer_seconds": elapsed,
        "ui_method": method,
        "ui_processed_frames": len(frames),
        "ui_preview_fps": float(fps),
        "presence_check": presence_info,
    }
    atomic_json(folder / "result.json", result)
    fig = Figure(figsize=(7, 2.8))
    ax = fig.subplots()
    ax.text(0.5, 0.5, "Số vật duy nhất: 0 (lớp vắng mặt)", ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    fig.tight_layout()
    summary = (
        f"## Số vật duy nhất: **0** — {text.strip()}\n"
        f"- {method}\n- Kiểm tra lớp (CLIP): không phát hiện \"{text.strip()}\" trong video"
    )
    return summary, str(output_video), fig, str(folder / "result.json")


def make_countyolo_verified_proposal_fn(model, device, min_mass=0.2, size=640, thr=0.0198, k=6):
    """Per-frame CountYOLO proposal hook using VerifiedCounter (CLIP + LVIS + Objects365 + COCO)."""
    import torchvision.transforms.functional as TF
    from utils.clip_verify import ClipVerifier, VerifiedCounter, default_vocab, lvis_names, o365_names
    from utils.scale_zoom import _peak_boxes

    base_names = default_vocab()
    extra = []
    for fn in (lvis_names, o365_names):
        try:
            extra.extend(fn())
        except Exception:
            pass
    verifier = ClipVerifier(
        model,
        base_names,
        cache_path=str(ROOT / "outputs" / "clip_text_cache.pt"),
    )
    verifier.add_vocab("all", base_names + extra)
    counter = VerifiedCounter(model, verifier, thr=thr, k=k, presence_vocab="all")

    def proposal_fn(image, text):
        rgb = image.convert("RGB")
        iw, ih = rgb.size
        x = TF.to_tensor(rgb.resize((size, size)))[None].to(device)
        dens, vinfo, aux = counter(x, text, return_aux=True)
        d = dens[0, 0].float()
        count_val = float(d.sum())
        if not vinfo.get("present", True) or count_val <= 0.0:
            return (
                0.0,
                {"present": False, "clip_score": vinfo.get("score", 0.0)},
                x.new_empty((0, 4)).cpu(),
                x.new_empty((0,)).cpu(),
            )
        ls = aux["log_size"][0, 0].float() if aux.get("log_size") is not None else None
        boxes, scores = _peak_boxes(d, ls, count_val, min_mass=min_mass)
        scale = boxes.new_tensor([iw / size, ih / size, iw / size, ih / size])
        return (
            count_val,
            {"present": True, "clip_score": vinfo.get("score", 0.0)},
            (boxes * scale).cpu(),
            scores.cpu(),
        )

    return proposal_fn


def run_video(method, video, frame_dir, text, fps, max_frames, get_countyolo, get_detector, device, progress,
              *, verify_presence=False, cancel_event=None):
    if method not in METHODS:
        raise ValueError("Phương pháp video không hợp lệ.")
    frames, stride = prepare_video(video, frame_dir, text, fps, max_frames, cancel_event=cancel_event)
    return run_video_frames(method, frames, text, fps, stride, get_countyolo, get_detector, device, progress,
                            verify_presence=verify_presence, cancel_event=cancel_event)


def run_video_frames(method, frames, text, fps, association_stride, get_countyolo, get_detector,
                     device, progress=None, *, offload_state_to_cpu=False, profile_gpu=False,
                     verify_presence=False, cancel_event=None):
    if method != METHODS[2] and len(frames) < 3:
        raise ValueError("SAM 2.1 cần ít nhất 3 frame cho bộ lọc thời gian.")

    started = time.perf_counter()
    check_cancelled(cancel_event)

    from matplotlib.figure import Figure
    from video.eval_common import atomic_json

    measure_gpu = profile_gpu and str(device).startswith("cuda")
    if measure_gpu:
        import torch

        torch.cuda.reset_peak_memory_stats(device)
    folder = Path(tempfile.mkdtemp(prefix="counting_ui_"))
    writer = None
    output_video = folder / "tracks.mp4"

    def on_frame(i, image, visible, count):
        nonlocal writer
        check_cancelled(cancel_event)
        canvas = np.array(image.convert("RGB"))
        height, width = canvas.shape[:2]
        for identity, pixels in visible.items():
            hue = int(identity) * 47 % 180
            color = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
            flat = canvas.reshape(-1, 3)
            flat[pixels] = (0.55 * flat[pixels] + 0.45 * color).astype(np.uint8)
            if len(pixels):
                ys, xs = np.divmod(pixels, width)
                cv2.putText(canvas, str(identity), (int(xs.min()), max(15, int(ys.min()))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if writer is None:
            writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
            if not writer.isOpened():
                raise RuntimeError("Không tạo được video minh họa.")
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    stage_labels = []

    def stage(label, current, total):
        check_cancelled(cancel_event)
        if progress is None:
            return
        if label and (not stage_labels or stage_labels[-1] != label):
            stage_labels.append(label)
        stage_idx = max(0, len(stage_labels) - 1)
        frac = min(0.99, (stage_idx + current / max(total, 1)) / 3.0)
        progress(frac, desc="Đang xử lý...")

    try:
        if method == METHODS[0]:
            from video.count_sam2 import count_video
            countyolo_model = get_countyolo(str(EXNOISE))
            proposal_fn = (
                make_countyolo_verified_proposal_fn(countyolo_model, device, min_mass=0.2)
                if verify_presence else None
            )
            result = count_video(countyolo_model, frames, text.strip(), device,
                                 min_mass=0.2, window=3, sam_checkpoint=SAM2_CKPT, on_frame=on_frame,
                                 progress=stage, proposal_fn=proposal_fn,
                                 offload_state_to_cpu=offload_state_to_cpu)
            prediction = result["count"]
            seconds = result["sec"]
            details = "Checkpoint: exnoise · min_mass=0.2 · window=3 · không chia ô"
        elif method == METHODS[1]:
            from video.ov_dquo_sam2_pipeline import count_video_ov_dquo_sam2
            result = count_video_ov_dquo_sam2(get_detector(), frames, text.strip(), device=str(device),
                                            threshold=0.26, tile_trigger=400, sam_checkpoint=SAM2_CKPT,
                                            on_frame=on_frame, progress=stage,
                                            offload_state_to_cpu=offload_state_to_cpu)
            prediction = result["count"]
            seconds = result["sec"]
            details = f"Ngưỡng=0.26 · tile_trigger=400 · window=3 · sau ghép ID: {result['stitched_count']}"
        else:
            from countfast import CountFastConfig, run_countfast_video
            paths = []
            for i, frame in enumerate(frames):
                check_cancelled(cancel_event)
                if isinstance(frame, (str, Path)):
                    paths.append(Path(frame))
                else:
                    path = folder / f"{i:06d}.png"
                    frame.save(path)
                    paths.append(path)
            cfg = CountFastConfig.from_env(
                base_checkpoint=str(OV_BASE),
                checkpoint=str(OV_TUNED),
                clip_checkpoint=str(CLIP_CKPT) if CLIP_CKPT.is_file() else None,
                device=str(device),
            )
            if progress is not None:
                progress(0.05, desc="Đang xử lý...")
            result = run_countfast_video(
                text.strip(), cfg, frame_paths=paths, output_dir=folder,
                downsample_factor=association_stride, save_video=False,
                cancel_check=lambda: check_cancelled(cancel_event),
                progress_cb=(lambda frac: progress(min(0.99, float(frac)), desc="Đang xử lý..."))
                if progress is not None else None,
            )
            prediction = result["prediction"]
            seconds = result["seconds"]["total"]
            import json
            from countfast.visualize import render_countfast_video
            payload = json.loads((folder / "points.json").read_text(encoding="utf-8"))
            if verify_presence and result.get("detector_evidence", {}).get("fallback_used") and prediction > 0:
                from app.video_presence import filter_countfast_fallback_tracks

                t_verify = time.perf_counter()
                prediction = filter_countfast_fallback_tracks(
                    paths,
                    payload,
                    text.strip(),
                    device,
                    cancel_check=lambda: check_cancelled(cancel_event),
                )
                seconds += time.perf_counter() - t_verify
                result["prediction"] = prediction
                result["identity"] = payload["identity"]
                atomic_json(folder / "points.json", payload)
            output_video = render_countfast_video(paths, payload, output_video, prompt=text.strip(), fps=float(fps))
            result["visualization_video"] = str(output_video)
            details = "OV-DQUO v2 · CMC-Box/ByteTrack · hậu kiểm DINOv2 + CLIP · ghép ID"
        if writer is not None:
            writer.release()
            writer = None
        output_video = Path(ensure_browser_mp4(output_video, in_place=True))
        if method == METHODS[2]:
            result["visualization_video"] = str(output_video)
        result.update(ui_method=method, ui_checkpoint=str(EXNOISE if method == METHODS[0] else OV_TUNED),
                      ui_processed_frames=len(frames), ui_preview_fps=float(fps),
                      ui_infer_seconds=round(float(seconds), 2))
        if profile_gpu:
            result.update(ui_device=str(device), ui_wall_seconds=time.perf_counter() - started)
        if measure_gpu:
            result.update(ui_peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                          ui_peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 1))
        atomic_json(folder / "result.json", result)
        fig = Figure(figsize=(7, 2.8))
        ax = fig.subplots()
        if method == METHODS[2]:
            ax.text(0.5, 0.5, f"Số vật duy nhất sau hậu kiểm: {prediction}", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            ax.plot(range(1, len(result["frame_counts"]) + 1), result["frame_counts"])
            ax.set(xlabel="Frame đã xử lý", ylabel="Số track hiện diện")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        summary = (f"## Số vật duy nhất: **{prediction}** — {text.strip()}\n"
                   f"- {method}\n- {len(frames)} frame · {seconds:.2f} giây\n- {details}\n"
                   "- Kết quả áp dụng cho các frame đã xử lý; FPS minh họa là tốc độ phát lại.")
        if method == METHODS[1]:
            summary += "\n- Số chính dùng ID SAM 2.1 trước ghép, đồng nhất với trường pred của runner đánh giá."
        if measure_gpu:
            summary += f"\n- {device} · peak reserved VRAM {result['ui_peak_reserved_mib'] / 1024:.2f} GiB"
        if progress is not None:
            progress(1.0, desc="Hoàn tất")
        return summary, str(output_video), fig, str(folder / "result.json")
    finally:
        if writer is not None:
            writer.release()
