"""UI adapters for the three reported video methods; algorithms stay in their backends."""
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["CountYOLO (exnoise) + SAM 2.1", "OV-DQUO v2 + SAM 2.1", "CountFast (OV-DQUO v2 + ByteTrack)"]
EXNOISE = ROOT / "checkpoints/density_head_best_vit_exnoise.pth"
OV_BASE = ROOT / "checkpoints/OVDQUO_ViT-L14_LVIS.pth"
OV_TUNED = ROOT / "checkpoints/ov_dquo_v2_vitl14_mm_ep12_fullval10.85.pth"


def load_frames(video, frame_dir, fps, limit):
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
            ok, frame = cap.read()
            if not ok:
                break
            if index / native + 1e-9 >= next_time:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                next_time += 1.0 / min(float(fps), native)
            index += 1
    finally:
        cap.release()
    return frames


def run_video(method, video, frame_dir, text, fps, max_frames, get_countyolo, get_detector, device, progress):
    import matplotlib.pyplot as plt
    from video.eval_common import atomic_json

    if method not in METHODS:
        raise ValueError("Phương pháp video không hợp lệ.")
    if not text.strip():
        raise ValueError("Cần tên vật cần đếm.")
    if fps <= 0 or int(max_frames) < 0:
        raise ValueError("FPS phải > 0; số frame tối đa phải >= 0.")
    frames = load_frames(video, frame_dir, fps, int(max_frames))
    association_stride = 1.0
    if video and not frame_dir:
        capture = cv2.VideoCapture(str(video))
        try:
            native_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            association_stride = max(1.0, native_fps / float(fps))
        finally:
            capture.release()
    if not frames:
        raise ValueError("Không có frame để xử lý.")
    if method != METHODS[2] and len(frames) < 3:
        raise ValueError("SAM 2.1 cần ít nhất 3 frame cho bộ lọc thời gian.")
    folder = Path(tempfile.mkdtemp(prefix="counting_ui_"))
    writer = None
    output_video = folder / "tracks.mp4"

    def on_frame(i, image, visible, count):
        nonlocal writer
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

    def stage(label, current, total):
        progress(current / max(total, 1), desc=label)

    try:
        if method == METHODS[0]:
            from video.count_sam2 import count_video
            result = count_video(get_countyolo(str(EXNOISE)), frames, text.strip(), device,
                                 min_mass=0.2, window=3, on_frame=on_frame, progress=stage)
            prediction = result["count"]
            seconds = result["sec"]
            details = "Checkpoint: exnoise · min_mass=0.2 · window=3 · không chia ô"
        elif method == METHODS[1]:
            from video.ov_dquo_sam2_pipeline import count_video_ov_dquo_sam2
            result = count_video_ov_dquo_sam2(get_detector(), frames, text.strip(), device=str(device),
                                            threshold=0.26, tile_trigger=400, on_frame=on_frame, progress=stage)
            prediction = result["count"]
            seconds = result["sec"]
            details = f"Ngưỡng=0.26 · tile_trigger=400 · window=3 · sau ghép ID: {result['stitched_count']}"
        else:
            from countfast import CountFastConfig, run_countfast_video
            paths = []
            for i, frame in enumerate(frames):
                if isinstance(frame, (str, Path)):
                    paths.append(Path(frame))
                else:
                    path = folder / f"{i:06d}.png"
                    frame.save(path)
                    paths.append(path)
            cfg = CountFastConfig.from_env(base_checkpoint=str(OV_BASE), checkpoint=str(OV_TUNED), device=str(device))
            stage("CountFast: SAHI → CMC-Box → DINOv2/CLIP → ghép ID", 0, 1)
            result = run_countfast_video(text.strip(), cfg, frame_paths=paths, output_dir=folder,
                                        downsample_factor=association_stride, save_video=False)
            prediction = result["prediction"]
            seconds = result["seconds"]["total"]
            import json
            from countfast.visualize import render_countfast_video
            payload = json.loads((folder / "points.json").read_text(encoding="utf-8"))
            output_video = render_countfast_video(paths, payload, output_video, prompt=text.strip(), fps=float(fps))
            result["visualization_video"] = str(output_video)
            details = "SAHI 2×2 · CMC-Box/ByteTrack · hậu kiểm DINOv2 + CLIP · ghép ID"
        result.update(ui_method=method, ui_checkpoint=str(EXNOISE if method == METHODS[0] else OV_TUNED),
                      ui_processed_frames=len(frames), ui_preview_fps=float(fps))
        atomic_json(folder / "result.json", result)
        fig, ax = plt.subplots(figsize=(7, 2.8))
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
        progress(1, desc="Hoàn tất")
        return summary, str(output_video), fig, str(folder / "result.json")
    finally:
        if writer is not None:
            writer.release()
