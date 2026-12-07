"""Single-image detection stages corresponding to the two OV-DQUO video methods."""
import time

import cv2
import numpy as np
from PIL import Image

IMAGE_METHODS = ["CountYOLO exnoise", "OV-DQUO v2 (nhánh SAM 2.1)", "OV-DQUO v2 + SAHI (nhánh CountFast)"]


def count_ov_image(method, image, text, detector):
    if method not in IMAGE_METHODS[1:]:
        raise ValueError("Phương pháp ảnh không hợp lệ.")
    if image is None or not text.strip():
        raise ValueError("Cần ảnh và tên vật cần đếm.")
    source = Image.fromarray(image).convert("RGB")
    started = time.perf_counter()
    if method == IMAGE_METHODS[1]:
        detected = detector.detect_with_features(source, text.strip(), threshold=0.26, tile_trigger=400)
        boxes = np.asarray(detected['boxes_xyxy'], dtype=np.float32).reshape(-1, 4)
        note = f"Detector OV-DQUO v2 · threshold=0.26 · chia ô khi ≥400 box · đã chia ô: {bool(detected['tiled'])}"
    else:
        from countfast.config import CountFastConfig
        from countfast.stage1_sahi import detect_sahi_points
        cfg = CountFastConfig()
        points, details = detect_sahi_points(source, text.strip(), detector, cfg.threshold,
                                            use_sahi=cfg.use_sahi, grid=cfg.sahi_grid,
                                            overlap=cfg.sahi_overlap, nms_iou=cfg.nms_iou)
        boxes = np.column_stack((points.xy - points.box_wh / 2, points.xy + points.box_wh / 2))
        note = (f"Stage 1 CountFast · threshold={cfg.threshold} · SAHI 2×2 + ảnh toàn cảnh · "
                f"overlap={cfg.sahi_overlap} · NMS IoU={cfg.nms_iou} · {details['sahi_slices']} ô")
    canvas = np.array(source).copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
    elapsed = time.perf_counter() - started
    summary = (f"## Đếm được: **{len(boxes)}** — {text.strip()}\n- {method}\n- {note}\n"
               f"- {elapsed * 1000:.0f} ms, gồm suy luận và vẽ box.\n"
               "- Đây là phần phát hiện trên ảnh; không chạy SAM 2.1, tracking, hậu kiểm theo track hoặc ghép ID. "
               "Số đếm là số box sau xử lý; không phải số vật duy nhất theo thời gian.")
    return summary, canvas
