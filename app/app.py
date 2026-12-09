"""
Giao diện CountYOLO (Gradio): đếm vật theo text trên ảnh và video.

    .venv/Scripts/python app/app.py            # mở http://127.0.0.1:7860 (hoặc cổng trống kế tiếp)
    python app/app.py --port 7861 --share
"""
import argparse
import gc
import html
import inspect
import json
import os
from pathlib import Path
import re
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

from utils.clip_verify import ClipVerifier, VerifiedCounter, default_vocab, lvis_names, o365_names  # noqa: E402
from utils.scale_zoom import _peak_boxes, density_tiled_count  # noqa: E402
from app.video_compare import compare_video  # noqa: E402
from app.video_ui import (  # noqa: E402
    CANCEL_EVENT,
    CHECKPOINT_DIR,
    EXNOISE,
    METHODS,
    RunCancelledError,
    ensure_browser_mp4,
    load_countyolo,
    load_detector,
    run_video,
)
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
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        _OV["detector"] = load_detector(DEVICE)
    return _OV["detector"]


def get_model(ckpt):
    if _MODEL["path"] != ckpt:
        _OV['detector'] = None
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        _MODEL.update(path=ckpt, model=load_countyolo(ckpt, DEVICE))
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
        match = re.search(r"\*\*(\d+)\*\*", summary)
        display_count = match.group(1) if match else "0"
        return _count_card(display_count), annotated, gr.update(value=None, visible=False), gr.update(value=[], visible=False)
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
    display_count = "0" if count < 0.05 else f"{count:.1f}"
    return _count_card(display_count), points, gr.update(value=heat, visible=True), gr.update(value=maps, visible=True)


def add_exemplar(exemplars, evt: gr.SelectData):
    exemplars = list(exemplars or [])
    if len(exemplars) < 3:
        exemplars.append(tuple(evt.index))
    return exemplars, f"Exemplar: {len(exemplars)}/3 — {exemplars}"


# ----------------------------------------------------------------- Video
def count_in_video(method, video, frame_dir, text, target_fps, max_frames, progress=gr.Progress(),
                   *, verify_presence=False, cancel_event=None):
    try:
        # Release the other method's cached weights before loading another GPU pipeline.
        if method != METHODS[0]:
            _VERIFY.update(model=None, vc=None)
            _MODEL.update(path=None, model=None)
        if method != METHODS[1]:
            _OV['detector'] = None
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        return run_video(
            method, video, frame_dir, text, target_fps, max_frames,
            get_model, get_ov_detector, DEVICE, progress,
            verify_presence=verify_presence, cancel_event=cancel_event,
        )
    except RunCancelledError:
        raise
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


ALL_METHODS = "All methods"
VIDEO_METHOD_CHOICES = [*METHODS, ALL_METHODS]
APP_CSS = """
#fps-slider .min_value,
#fps-slider .max_value,
#fps-slider .range_slider > span,
#fps-slider .range_slider span.min,
#fps-slider .range_slider span.max {
    display: none !important;
}
"""


def _count_card(value="—", label="Số lượng đếm được", note=""):
    note_html = (
        f'<div style="margin-top:6px;font-size:13px;color:var(--body-text-color-subdued, #9ca3af);">'
        f'{html.escape(str(note))}</div>'
        if note else ""
    )
    return (
        '<div style="border:1px solid var(--border-color-primary, #374151);'
        'background:var(--background-fill-secondary, #1f2937);'
        'border-radius:10px;padding:16px 20px;min-height:92px;'
        'display:flex;flex-direction:column;justify-content:center;">'
        f'<div style="font-size:13px;opacity:0.8;margin-bottom:4px;">{html.escape(str(label))}</div>'
        f'<div style="font-size:32px;font-weight:700;line-height:1.15;">{html.escape(str(value))}</div>'
        f'{note_html}</div>'
    )


def _stats_card(count="—", elapsed="—", note=""):
    note_html = (
        f'<div style="grid-column:1 / -1;font-size:13px;'
        f'color:var(--body-text-color-subdued, #9ca3af);">{html.escape(str(note))}</div>'
        if note else ""
    )
    box_style = (
        "border:1px solid var(--border-color-primary, #374151);"
        "background:var(--background-fill-secondary, #1f2937);"
        "border-radius:10px;padding:14px 18px;min-height:92px;"
        "display:flex;flex-direction:column;justify-content:center;"
    )
    return (
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">'
        f'<div style="{box_style}">'
        '<div style="font-size:13px;opacity:0.8;margin-bottom:4px;">Số lượng đếm được</div>'
        f'<div style="font-size:32px;font-weight:700;line-height:1.15;">{html.escape(str(count))}</div>'
        '</div>'
        f'<div style="{box_style}">'
        '<div style="font-size:13px;opacity:0.8;margin-bottom:4px;">Thời gian suy luận</div>'
        f'<div style="font-size:32px;font-weight:700;line-height:1.15;">{html.escape(str(elapsed))}</div>'
        '</div>'
        f'{note_html}</div>'
    )


def _extract_video_stats(json_path):
    if not json_path:
        return "—", "—"
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    count = payload.get("prediction", payload.get("count", "—"))
    sec = payload.get("ui_infer_seconds")
    if sec is None:
        sec = payload.get("sec")
    if sec is None and isinstance(payload.get("seconds"), dict):
        sec = payload["seconds"].get("total")
    elapsed = f"{float(sec):.2f}s" if sec is not None else "—"
    return str(count), elapsed


def normalize_uploaded_video(video):
    if not video:
        return None
    path = video.get("video") or video.get("path") if isinstance(video, dict) else str(video)
    if not path:
        return gr.update()
    fixed = ensure_browser_mp4(path, in_place=False)
    if Path(fixed) == Path(path):
        return gr.update()
    return fixed


def _hidden_api_kwargs(trigger):
    params = inspect.signature(trigger).parameters
    if "api_visibility" in params:
        return {"api_visibility": "undocumented"}
    if "show_api" in params:
        return {"show_api": False}
    return {}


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
- CountYOLO + SAM 2.1: proposal density → mask → lọc thời gian → ID.
- OV-DQUO v2 + SAM 2.1: phát hiện → mask → lọc thời gian → ID; báo riêng số sau ghép ID.
- OV-DQUO v2 + ByteTrack: OV-DQUO v2 → CMC-Box/ByteTrack → DINOv2/CLIP → ghép ID.
Kết quả demo phụ thuộc frame được chọn; không tự động tương đương benchmark lịch sử.
"""


def build(gpus=1, offload_state_to_cpu=False):
    devices = tuple(f"cuda:{index}" for index in range(gpus)) if DEVICE.type == "cuda" else ("cpu",)

    def count_all(video, frame_dir, text, fps, max_frames, verify_presence=False, cancel_event=None):
        _VERIFY.update(model=None, vc=None)
        _MODEL.update(path=None, model=None)
        _OV["detector"] = None
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        try:
            yield from compare_video(
                video, frame_dir, text, fps, max_frames, devices, offload_state_to_cpu,
                verify_presence=verify_presence, cancel_event=cancel_event,
            )
        except RunCancelledError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc

    blocks_kwargs = {"title": "Counting in Video"}
    if "css" in inspect.signature(gr.Blocks).parameters:
        blocks_kwargs["css"] = APP_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# Counting in Video")
        with gr.Tabs(selected="video"):
            with gr.Tab("Đếm video", id="video"):
                video_method = gr.Radio(VIDEO_METHOD_CHOICES, value=METHODS[0], label="Phương pháp")
                with gr.Row():
                    with gr.Column(scale=1):
                        vid = gr.Video(label="Video", sources=["upload"], format="mp4")
                        vtext = gr.Textbox(label="Text prompt", placeholder="vd: penguin")
                        vfps = gr.Slider(1, 30, 3, step=1, label="FPS", elem_id="fps-slider")
                        vverify = gr.Checkbox(True, label="Kiểm tra lớp bằng CLIP (chống đếm nhầm lớp)", visible=False)
                        with gr.Row():
                            vrun = gr.Button("Run", variant="primary")
                            vstop = gr.Button("Stop", variant="stop")
                            vclear = gr.Button("Clear")
                    with gr.Column(scale=1):
                        tab_outputs = []
                        with gr.Tabs(selected=METHODS[0]) as result_tabs:
                            for label in METHODS:
                                with gr.Tab(label, id=label):
                                    tab_outputs.append(gr.HTML(_stats_card("—", "—")))
                                    tab_outputs.append(gr.Video(label="Video kết quả"))

                def _release_gpu():
                    _VERIFY.update(model=None, vc=None)
                    _MODEL.update(path=None, model=None)
                    _OV["detector"] = None
                    gc.collect()
                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()

                def _reset_tabs():
                    items = []
                    for _ in METHODS:
                        items.extend([_stats_card("—", "—"), None])
                    return items

                def run_video_ui(selected_method, video, text, fps, verify):
                    CANCEL_EVENT.clear()
                    if not video or not (text or "").strip():
                        raise gr.Error("Cần tải video lên và nhập Text prompt.")
                    if selected_method == ALL_METHODS:
                        try:
                            for branch_results in count_all(
                                video, "", text, fps, 0, verify_presence=bool(verify), cancel_event=CANCEL_EVENT
                            ):
                                items = []
                                for idx in range(len(METHODS)):
                                    b_summary, b_video, b_fig, b_json = branch_results[4 * idx:4 * idx + 4]
                                    if b_fig is not None:
                                        plt.close(b_fig)
                                    if b_json:
                                        cnt, sec = _extract_video_stats(b_json)
                                        items.extend([_stats_card(cnt, sec), b_video])
                                    elif isinstance(b_summary, str) and "failed" in b_summary.lower():
                                        err_note = b_summary.splitlines()[-1] if b_summary.splitlines() else b_summary
                                        items.extend([_stats_card("Lỗi", "—", note=err_note), None])
                                    else:
                                        items.extend([_stats_card("Đang xử lý...", "—"), None])
                                yield items
                        except RunCancelledError:
                            yield [_stats_card("Đã dừng", "—") if i % 2 == 0 else None for i in range(2 * len(METHODS))]
                        finally:
                            _release_gpu()
                        return

                    idx = METHODS.index(selected_method)
                    pending = []
                    for i in range(len(METHODS)):
                        if i == idx:
                            pending.extend([_stats_card("Đang xử lý...", "—"), None])
                        else:
                            pending.extend([gr.update(), gr.update()])
                    yield pending
                    try:
                        _, out_video, fig, json_path = count_in_video(
                            selected_method, video, "", text, fps, 0, progress=None,
                            verify_presence=bool(verify), cancel_event=CANCEL_EVENT,
                        )
                        if fig is not None:
                            plt.close(fig)
                        cnt, sec = _extract_video_stats(json_path)
                        done = []
                        for i in range(len(METHODS)):
                            if i == idx:
                                done.extend([_stats_card(cnt, sec), out_video])
                            else:
                                done.extend([gr.update(), gr.update()])
                        yield done
                    except RunCancelledError:
                        stopped = []
                        for i in range(len(METHODS)):
                            if i == idx:
                                stopped.extend([_stats_card("Đã dừng", "—"), None])
                            else:
                                stopped.extend([gr.update(), gr.update()])
                        yield stopped
                    finally:
                        _release_gpu()

                def stop_video_ui():
                    CANCEL_EVENT.set()

                def clear_video_ui():
                    CANCEL_EVENT.set()
                    _release_gpu()
                    return [None, *_reset_tabs()]

                def _select_tab_for_method(selected):
                    if selected in METHODS:
                        return gr.update(selected=selected)
                    return gr.update()

                video_method.change(
                    _select_tab_for_method,
                    video_method,
                    result_tabs,
                    queue=False,
                    **_hidden_api_kwargs(video_method.change),
                )
                vid.upload(
                    normalize_uploaded_video,
                    vid,
                    vid,
                    queue=False,
                    **_hidden_api_kwargs(vid.upload),
                )
                vid.clear(
                    lambda: None,
                    None,
                    vid,
                    queue=False,
                    **_hidden_api_kwargs(vid.clear),
                )
                vrun.click(
                    lambda selected: gr.update(selected=METHODS[2] if selected == ALL_METHODS else selected),
                    video_method,
                    result_tabs,
                    queue=False,
                    **_hidden_api_kwargs(vrun.click),
                )
                vtext.submit(
                    lambda selected: gr.update(selected=METHODS[2] if selected == ALL_METHODS else selected),
                    video_method,
                    result_tabs,
                    queue=False,
                    **_hidden_api_kwargs(vtext.submit),
                )
                run_event = vrun.click(
                    run_video_ui,
                    [video_method, vid, vtext, vfps, vverify],
                    tab_outputs,
                    concurrency_id="counting",
                    concurrency_limit=1,
                    show_progress="minimal",
                )
                submit_event = vtext.submit(
                    run_video_ui,
                    [video_method, vid, vtext, vfps, vverify],
                    tab_outputs,
                    concurrency_id="counting",
                    concurrency_limit=1,
                    show_progress="minimal",
                )
                vstop.click(
                    stop_video_ui,
                    None,
                    None,
                    cancels=[run_event, submit_event],
                    queue=False,
                    **_hidden_api_kwargs(vstop.click),
                )
                vclear.click(
                    clear_video_ui,
                    None,
                    [vid, *tab_outputs],
                    cancels=[run_event, submit_event],
                    queue=False,
                    **_hidden_api_kwargs(vclear.click),
                )
            with gr.Tab("Đếm ảnh", id="image", visible=False):
                image_method = gr.Radio(IMAGE_METHODS, value=IMAGE_METHODS[0], label="Phương pháp")
                exemplars = gr.State([])
                with gr.Row():
                    with gr.Column(scale=1):
                        img = gr.Image(label="Ảnh (click vào 1–3 vật để làm exemplar, tuỳ chọn)", type="numpy")
                        text = gr.Textbox(label="Text prompt", placeholder="vd: apples")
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
                        summary = gr.HTML(_count_card("—"))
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
            with gr.Tab("Mô hình", id="about", visible=False):
                gr.Markdown(ABOUT)
    return demo


def _launch_css_kwargs(demo):
    launch_params = inspect.signature(demo.launch).parameters
    blocks_params = inspect.signature(gr.Blocks).parameters
    if "css" in launch_params and "css" not in blocks_params:
        return {"css": APP_CSS}
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=None,
                   help="Mặc định: cổng trống đầu tiên từ 7860 (Gradio tự tìm nếu 7860 đang bận)")
    p.add_argument("--share", action="store_true")
    p.add_argument("--gpus", type=int, choices=(1, 2, 3), default=1,
                   help="Number of visible CUDA GPUs to use for video comparison (default: 1).")
    p.add_argument("--sam-state-on-cpu", action="store_true",
                   help="Keep SAM 2.1 tracking state in CPU memory during video comparison.")
    a = p.parse_args()
    if a.gpus > 1 and a.gpus > torch.cuda.device_count():
        p.error(f"Requested {a.gpus} GPUs, but only {torch.cuda.device_count()} CUDA GPUs are visible.")
    print(f"Thiết bị: {DEVICE} | Checkpoints: {CHECKPOINT_DIR} | CountYOLO: {DEFAULT_CKPT}")
    demo = build(a.gpus, a.sam_state_on_cpu)
    demo.queue(default_concurrency_limit=1).launch(server_port=a.port, share=a.share, **_launch_css_kwargs(demo))


if __name__ == "__main__":
    main()
