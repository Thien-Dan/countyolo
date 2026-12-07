"""
Giao diện CountYOLO (Gradio): đếm vật theo text trên ảnh và video.

    .venv/Scripts/python app/app.py            # mở http://127.0.0.1:7860 (hoặc cổng trống kế tiếp)
    python app/app.py --port 7861 --share
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from PIL import Image  # noqa: E402

from models.density_yolo import DensityYOLOWorld  # noqa: E402
from utils.clip_verify import ClipVerifier, VerifiedCounter, default_vocab, lvis_names, o365_names  # noqa: E402
from utils.scale_zoom import _peak_boxes, density_tiled_count  # noqa: E402
from app.video_ui import METHODS, EXNOISE, OV_BASE, OV_TUNED, run_video  # noqa: E402
from app.image_ui import IMAGE_METHODS, count_ov_image  # noqa: E402

# exnoise: exmix2 fine-tune thêm với exemplar nhiễu (FSC-147 test 17.89, chia ô 16.53), dùng cùng CLIP kiểm tra lớp
DEFAULT_CKPT = str(EXNOISE)
# Ngưỡng điểm có mặt của CLIP (utils/clip_verify.VerifiedCounter), chọn trên FSC-147 VAL bằng tools/clip_verify_eval.py
# (nhỏ nhất sao cho đếm TB khi hỏi sai lớp <= 0.5) với checkpoint exmix2
# thiend27/countyolo-density-vit-exnoise (checkpoint exnoise, K=6, điểm có mặt theo từ vựng base + LVIS + Objects365,
# ngưỡng = nhỏ nhất giữ val đếm TB sai lớp <= 0.75): test hỏi sai lớp 0.77, chặn nhầm 3.0%, MAE 18.38
CLIP_THR = 0.0198
CLIP_K = 6
SIZE = 640
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = {"path": None, "model": None}
_OV = {"detector": None}
_VERIFY = {"model": None, "vc": None}


def get_ov_detector():
    if _OV["detector"] is None:
        _VERIFY.update(model=None, vc=None)
        _MODEL.update(path=None, model=None)
        import gc
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        from models.ov_dquo_video_detector import load_ov_dquo_video_detector
        base = OV_BASE if OV_BASE.is_file() else OV_BASE.with_name("ovdquo_vitl14_lvis.pth")
        _OV["detector"] = load_ov_dquo_video_detector(str(base), str(OV_TUNED), device=str(DEVICE))
    return _OV["detector"]


def get_model(ckpt):
    if _MODEL["path"] != ckpt:
        _OV['detector'] = None
        import gc
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        m = DensityYOLOWorld(os.path.join(ROOT, "yolov8s-world.pt") if os.path.exists(
            os.path.join(ROOT, "yolov8s-world.pt")) else "yolov8s-world.pt")
        m.load_head(ckpt, map_location="cpu")
        m.to(DEVICE).eval_mode()
        _MODEL.update(path=ckpt, model=m)
    return _MODEL["model"]


def get_verifier(model):
    """CountYOLO + CLIP kiểm tra lớp trong một lượt (dùng lại CLIP mà YOLO-World đã nạp)."""
    if _VERIFY["model"] is not model:
        v = ClipVerifier(model, default_vocab(), cache_path=os.path.join(ROOT, "outputs", "clip_text_cache.pt"))
        v.add_vocab("all", default_vocab() + lvis_names() + o365_names())
        _VERIFY.update(model=model, vc=VerifiedCounter(model, v, thr=CLIP_THR, k=CLIP_K, presence_vocab="all"))
    return _VERIFY["vc"]


def colorize(m, size):
    """Bản đồ (H, W) -> ảnh RGB colormap jet, resize về size (w, h)."""
    m = np.asarray(m, dtype=np.float32)
    m = (m - m.min()) / max(float(m.max() - m.min()), 1e-6)
    rgb = (plt.get_cmap("jet")(m)[..., :3] * 255).astype(np.uint8)
    return cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST)


def draw_points(img, boxes, ids=None, radius=None):
    """Vẽ chấm tại tâm box; tô màu theo id track nếu có."""
    out = np.array(img).copy()
    r = radius or max(3, int(min(out.shape[:2]) / 120))
    for k, b in enumerate(boxes):
        cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        if ids is None:
            color = (255, 230, 0)
        else:
            h = (ids[k] * 47) % 180
            color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2RGB)[0, 0])
        cv2.circle(out, (cx, cy), r, color, -1)
        cv2.circle(out, (cx, cy), r, (0, 0, 0), 1)
    return out


# ----------------------------------------------------------------- Ảnh
@torch.no_grad()
def count_image(method, image, text, exemplars, verify, use_tiling, ttn_thr, min_mass):
    if image is None or not text.strip():
        raise gr.Error("Cần ảnh và tên vật cần đếm (vd: apples, people, penguins).")
    if method not in IMAGE_METHODS:
        raise gr.Error("Phương pháp ảnh không hợp lệ.")
    if method != IMAGE_METHODS[0]:
        try:
            summary, annotated = count_ov_image(method, image, text, get_ov_detector())
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc
        return summary, annotated, gr.update(value=None, visible=False), gr.update(value=[], visible=False)
    model = get_model(DEFAULT_CKPT)
    img = Image.fromarray(image).convert("RGB")
    W, H = img.size
    t0 = time.perf_counter()
    x = TF.to_tensor(img.resize((SIZE, SIZE)))[None].to(DEVICE)
    ex = None
    if exemplars:
        ex = [torch.tensor([[px * SIZE / W, py * SIZE / H] for px, py in exemplars], dtype=torch.float32)]
    vinfo = None
    if verify:
        dens, vinfo, aux = get_verifier(model)(x, text.strip(), exemplar_points=ex, return_aux=True)
    else:
        _, dens, aux = model(x, [text.strip()], exemplar_points=ex, return_aux=True)
    d = dens[0, 0].float()
    count = float(d.sum())
    tiled = False
    if use_tiling and not exemplars and (vinfo is None or vinfo["present"]):
        # exemplar CLIP chọn ở lượt toàn ảnh -> dùng lại prototype cho các ô
        protos = aux["protos"] if vinfo is not None and vinfo["use_clip"] else None
        count, info = density_tiled_count(model, img, text.strip(), DEVICE, count_thr=ttn_thr, grid=2, protos=protos)
        tiled = info["tiled"]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    ls = aux["log_size"][0, 0].float() if aux["log_size"] is not None else None
    boxes, _ = _peak_boxes(d, ls, float(d.sum()), min_mass=min_mass)
    boxes = (boxes * torch.tensor([W / SIZE, H / SIZE] * 2)).numpy()
    points = draw_points(img, boxes)
    for px, py in exemplars or []:
        cv2.drawMarker(points, (int(px), int(py)), (255, 0, 0), cv2.MARKER_STAR, 24, 3)
    if vinfo is not None and vinfo["use_clip"]:
        for px, py in (vinfo["clip_points"] * torch.tensor([W / SIZE, H / SIZE])).tolist():
            cv2.drawMarker(points, (int(px), int(py)), (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    heat = (0.45 * np.array(img) + 0.55 * colorize(d.cpu(), (W, H))).astype(np.uint8)
    maps = [(colorize(aux["coarse"][0, 0].float().cpu(), (320, 320)), "Density thô (bước 1)"),
            (colorize(aux["text_map"][0, 0].float().cpu(), (320, 320)), "Text Map (YOLO-World)"),
            (colorize(aux["sim_p3"][0, -1].float().cpu(), (320, 320)), "Similarity P3")]
    if aux.get("sim_vit") is not None:
        maps.append((colorize(aux["sim_vit"][0, -1].float().cpu(), (320, 320)), "Similarity DINOv2"))
    loc = aux["exemplar_locations"][0].cpu().numpy()
    g = d.shape[-1]
    note = "exemplar do bạn chọn" if exemplars else \
        "exemplar do CLIP chọn (dấu + xanh): cảnh có nhiều loại vật" if vinfo is not None and vinfo["use_clip"] else \
        f"exemplar tự chọn tại ô {[(int(i % g), int(i // g)) for i in loc]}"
    if vinfo is not None:
        verdict = f"có \"{text.strip()}\" trong ảnh" if vinfo["present"] else \
            f"**KHÔNG có \"{text.strip()}\"** trong ảnh → đếm 0"
        if not vinfo["present"]:
            note = "không đếm (lớp được hỏi vắng mặt)"
        note += (f"\n- Kiểm tra lớp (CLIP): điểm {vinfo['score']:.3f} {'≥' if vinfo['present'] else '<'} ngưỡng "
                 f"{CLIP_THR:.3f} → {verdict}")
    summary = (f"## Đếm được: **{count:.1f}** \"{text.strip()}\"\n"
               f"- {len(boxes)} điểm vật (đỉnh density, min_mass={min_mass:g})"
               f"{' · đã chia ảnh 2×2 (đếm ≥ ' + str(int(ttn_thr)) + ')' if tiled else ''}\n"
               f"- {note}\n- Thời gian: {ms:.0f} ms trên {DEVICE.type.upper()}")
    return summary, points, gr.update(value=heat, visible=True), gr.update(value=maps, visible=True)


def add_exemplar(exemplars, evt: gr.SelectData):
    exemplars = list(exemplars or [])
    if len(exemplars) < 3:
        exemplars.append(tuple(evt.index))
    return exemplars, f"Exemplar: {len(exemplars)}/3 — {exemplars}"


# ----------------------------------------------------------------- Video
def count_in_video(method, video, frame_dir, text, target_fps, max_frames, progress=gr.Progress()):
    try:
        # Release the other method's cached weights before loading another GPU pipeline.
        import gc
        if method != METHODS[0]:
            _VERIFY.update(model=None, vc=None)
            _MODEL.update(path=None, model=None)
        if method != METHODS[1]:
            _OV['detector'] = None
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        return run_video(method, video, frame_dir, text, target_fps, max_frames,
                         get_model, get_ov_detector, DEVICE, progress)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


ABOUT = """
### Kiến trúc (arch `vit`)
```
Ảnh 640 ─► YOLO-World v8s (đóng băng) ─► P3/P4/P5 + Text Map (khớp tên lớp)
       ├─► Sobel ─► Edge Map
       └─► DINOv2-small (đóng băng, 560px) ─► token 384ch 40×40
Bước 1  Density Head [P3 | Text | Edge | ViT 64ch] ─► density thô
Bước 2  5 đỉnh density thô = exemplar ─► similarity P3 / P4 / DINOv2
        Refine Head ─► density cuối  →  SỐ ĐẾM = tổng density
Bước 3  Scale Head ─► kích thước vật
```
Chỉ ~0.6M tham số được train. Ảnh rất đông (đếm ≥ 400) được chia 2×2 và đếm lại.

### Kết quả (Kaggle T4)
| | FSC-147 test MAE | Thời gian/ảnh |
|---|---|---|
| CountYOLO (exnoise) + chia ô | **16.53** | ~44 ms |
| CountYOLO (exnoise), fp16 + compile + CLIP kiểm tra lớp | 18.38 | ~40 ms |
| CountGD-Box (CountVid) | 15.01 | ~422 ms |
| YOLO-Count (ICCV 2025) | 14.80 | — |
| RT-Counter (preprint 2026) | 13.30 | — |

Chống nhầm lớp (CLIP kiểm tra, FSC-147 test): hỏi lớp không có trong ảnh → đếm TB 0.77 (không kiểm tra: ~60).

### Ba phương pháp video
- CountYOLO exnoise + SAM 2.1: proposal density → mask → lọc thời gian → ID.
- OV-DQUO v2 + SAM 2.1: phát hiện → mask → lọc thời gian → ID; báo riêng số sau ghép ID.
- CountFast: OV-DQUO v2 + SAHI → CMC-Box/ByteTrack → DINOv2/CLIP → ghép ID.
Kết quả demo phụ thuộc frame được chọn; không tự động tương đương benchmark lịch sử.
"""


def build():
    with gr.Blocks(title="Counting in video") as demo:
        gr.Markdown("# Counting in video — CountYOLO · OV-DQUO + SAM 2.1 · CountFast")
        with gr.Tab("Đếm ảnh"):
            image_method = gr.Radio(IMAGE_METHODS, value=IMAGE_METHODS[0], label="Phương pháp ảnh")
            gr.Markdown("CountYOLO đếm bằng density. Hai nhánh OV-DQUO dùng phần phát hiện trên ảnh: detector v2 và detector v2 + SAHI của CountFast. Tracking và ghép ID chỉ chạy ở tab video.")
            exemplars = gr.State([])
            with gr.Row():
                with gr.Column(scale=1):
                    img = gr.Image(label="Ảnh (click vào 1–3 vật để làm exemplar, tuỳ chọn)", type="numpy")
                    text = gr.Textbox(label="Đếm cái gì?", placeholder="vd: apples")
                    ex_info = gr.Markdown("Exemplar: 0/3 (để trống = tự chọn)")
                    verify = gr.Checkbox(True, label="Kiểm tra lớp bằng CLIP (chống đếm nhầm lớp, CountYOLO)")
                    with gr.Row():
                        clear = gr.Button("Xoá exemplar")
                        run = gr.Button("Đếm", variant="primary")
                    with gr.Accordion("Tuỳ chọn CountYOLO", open=False) as countyolo_options:
                        tiling = gr.Checkbox(True, label="Chia ảnh 2×2 khi rất đông")
                        thr = gr.Slider(50, 1000, 400, step=50, label="Ngưỡng chia ô (số đếm)")
                        mm = gr.Slider(0, 0.7, 0.2, step=0.05, label="min_mass khi vẽ điểm vật")
                with gr.Column(scale=1):
                    summary = gr.Markdown()
                    pts = gr.Image(label="Kết quả: điểm vật / bounding box")
                    heat = gr.Image(label="Density")
            maps = gr.Gallery(label="Bản đồ trung gian", columns=4, height=300)
            img.select(add_exemplar, exemplars, [exemplars, ex_info])
            img.upload(lambda: ([], "Exemplar: 0/3 (để trống = tự chọn)"), None, [exemplars, ex_info])
            clear.click(lambda: ([], "Exemplar: 0/3 (để trống = tự chọn)"), None, [exemplars, ex_info])
            image_method.change(
                lambda method: [gr.update(visible=method == IMAGE_METHODS[0])] * 4,
                image_method, [verify, countyolo_options, ex_info, clear],
            )
            inputs = [image_method, img, text, exemplars, verify, tiling, thr, mm]
            run.click(count_image, inputs, [summary, pts, heat, maps], concurrency_id="counting", concurrency_limit=1)
            text.submit(count_image, inputs, [summary, pts, heat, maps], concurrency_id="counting", concurrency_limit=1)
        with gr.Tab("Đếm video"):
            method = gr.Radio(METHODS, value=METHODS[0], label="Phương pháp video")
            gr.Markdown("Cấu hình cố định theo backend. Thư mục frame giữ nguyên thứ tự; 0 = xử lý toàn bộ. FPS chỉ lấy mẫu video tải lên và đặt tốc độ phát minh họa.")
            with gr.Row():
                with gr.Column(scale=1):
                    vid = gr.Video(label="Video")
                    fdir = gr.Textbox(label="…hoặc thư mục frame (vd data/VideoCount/Penguins/frames/penguins_1)")
                    vtext = gr.Textbox(label="Đếm cái gì?", placeholder="vd: penguin")
                    with gr.Row():
                        vfps = gr.Slider(1, 10, 3, step=1, label="FPS lấy mẫu (video)")
                        vmax = gr.Number(value=0, minimum=0, precision=0, label="Số frame tối đa (0 = toàn bộ)")
                    vrun = gr.Button("Đếm video", variant="primary")
                with gr.Column(scale=1):
                    vsum = gr.Markdown()
                    vgif = gr.Video(label="Track (màu = ID)")
                    vjson = gr.File(label="Kết quả và cấu hình JSON")
                    vplot = gr.Plot(label="Số đếm theo frame")
            vrun.click(count_in_video, [method, vid, fdir, vtext, vfps, vmax], [vsum, vgif, vplot, vjson],
                       concurrency_id="counting", concurrency_limit=1)
        with gr.Tab("Mô hình"):
            gr.Markdown(ABOUT)
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=None,
                   help="Mặc định: cổng trống đầu tiên từ 7860 (Gradio tự tìm nếu 7860 đang bận)")
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    print(f"Thiết bị: {DEVICE} | CountYOLO: {DEFAULT_CKPT}")
    build().queue(default_concurrency_limit=1).launch(server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
