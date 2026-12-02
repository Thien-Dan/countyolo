"""Stage 1: Open-vocabulary SAHI detection with dual-band high/low isolation."""

import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .types import FramePoints


class SliceDetector(Protocol):
    def detect_with_features(
        self,
        pil_image: Image.Image,
        prompt: str,
        threshold: float = 0.26,
        tile_trigger: int = 400,
    ) -> dict: ...


def box_centers(boxes: NDArray[np.float32]) -> FramePoints:
    centers = ((boxes[:, :2] + boxes[:, 2:]) * 0.5).astype(np.float32, copy=False)
    return FramePoints(centers, np.full_like(centers, np.nan), np.zeros(len(centers), dtype=np.float32))


def slice_regions(
    size: tuple[int, int], rows: int, cols: int, overlap: float
) -> list[tuple[int, int, int, int]]:
    """Return full-coverage overlapping crops in frame XYXY pixels."""

    def axis(length: int, count: int) -> tuple[list[int], int]:
        count = min(count, length)
        extent = math.ceil(length / (count - (count - 1) * overlap))
        starts = np.linspace(0, length - extent, count).round().astype(int).tolist()
        return list(dict.fromkeys(starts)), extent

    xs, width = axis(size[0], cols)
    ys, height = axis(size[1], rows)
    return [(x, y, x + width, y + height) for y in ys for x in xs]


def _box_intersections(left: NDArray[np.float32], right: NDArray[np.float32]) -> NDArray[np.float32]:
    low = np.maximum(left[:, None, :2], right[None, :, :2])
    high = np.minimum(left[:, None, 2:], right[None, :, 2:])
    return (high - low).clip(min=0).prod(axis=-1)


def _suppress_covered_low_boxes(
    xyxy: NDArray[np.float32],
    areas: NDArray[np.float32],
    high_keep: NDArray[np.intp],
    low_keep: NDArray[np.intp],
) -> NDArray[np.intp]:
    """Drop low-score boxes heavily overlapped by kept high-score boxes."""
    if not len(high_keep) or not len(low_keep):
        return low_keep
    inter = _box_intersections(xyxy[low_keep], xyxy[high_keep])
    low_areas = np.maximum(areas[low_keep], 1e-6)[:, None]
    high_areas = np.maximum(areas[high_keep], 1e-6)[None, :]
    union = np.maximum(low_areas + high_areas - inter, 1e-6)
    iou = inter / union
    iom = inter / np.minimum(low_areas, high_areas)
    covered_by_high = ((iou >= 0.50) | (iom >= 0.70)).any(axis=1)
    return low_keep[~covered_by_high]


def _nested_box_keep(xyxy: NDArray[np.float32], scores: NDArray[np.float32]) -> NDArray[np.bool_]:
    areas = (xyxy[:, 2:] - xyxy[:, :2]).prod(axis=1)
    centers = (xyxy[:, :2] + xyxy[:, 2:]) * 0.5
    keep = np.ones(len(xyxy), dtype=bool)
    for larger in np.argsort(-areas, kind="stable"):
        if not keep[larger]:
            continue
        box = xyxy[larger]
        inside = ((centers >= box[:2]) & (centers <= box[2:])).all(axis=1)
        cands = np.flatnonzero(keep & inside & (areas < areas[larger]))
        if not cands.size:
            continue
        intersection = _box_intersections(xyxy[larger : larger + 1], xyxy[cands])[0]
        contained = cands[intersection >= 0.70 * areas[cands]]
        if not contained.size:
            continue
        children = contained[
            (areas[contained] >= 0.18 * areas[larger])
            & (areas[contained] <= 0.80 * areas[larger])
            & (scores[contained] >= scores[larger] - 0.10)
        ]
        if len(children) >= 2:
            child_inter = _box_intersections(xyxy[children], xyxy[children])
            child_areas = areas[children]
            child_union = child_areas[:, None] + child_areas[None, :] - child_inter
            child_iou = np.divide(
                child_inter, child_union, out=np.zeros_like(child_inter), where=child_union > 0
            )
            child_min = np.minimum(child_areas[:, None], child_areas[None, :])
            child_iom = np.divide(
                child_inter, child_min, out=np.zeros_like(child_inter), where=child_min > 0
            )
            distinct = (child_iou < 0.25) & (child_iom < 0.40)
            np.fill_diagonal(distinct, False)
            if distinct.any():
                keep[larger] = False
                continue
        keep[contained[scores[contained] <= scores[larger] + 0.08]] = False
    return keep


def detect_sahi_points(
    image: Image.Image,
    prompt: str,
    detector: SliceDetector,
    threshold: float,
    *,
    use_sahi: bool = True,
    grid: tuple[int, int] = (2, 2),
    overlap: float = 0.20,
    nms_iou: float = 0.50,
    merge: bool = True,
    high_threshold: float | None = None,
) -> tuple[FramePoints, dict[str, int]]:
    full_region = (0, 0, *image.size)
    if use_sahi:
        rows, cols = grid
        regions = slice_regions(image.size, rows, cols, overlap)
        slices = [region for region in regions if region != full_region]
    else:
        slices = []
    boxes: list[NDArray[np.float32]] = []
    confidences: list[NDArray[np.float32]] = []
    edge_flags: list[NDArray[np.bool_]] = []

    for region in [full_region, *slices]:
        x0, y0, x1, y1 = region
        patch = image if region == full_region else image.crop(region)
        detected = detector.detect_with_features(patch, prompt, threshold=threshold, tile_trigger=0)
        xyxy = np.asarray(detected["boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(detected["scores"], dtype=np.float32)
        valid = np.isfinite(xyxy).all(axis=1) & np.isfinite(scores) & (scores > threshold)
        bounds = np.asarray([*patch.size, *patch.size], dtype=np.float32)
        local = xyxy[valid].clip(0, bounds)
        keep = (local[:, 2:] > local[:, :2]).all(axis=1)
        local = local[keep]
        boxes.append(local + np.asarray([x0, y0, x0, y0], dtype=np.float32))
        confidences.append(scores[valid][keep])
        internal_edges = [x0 > 0, y0 > 0, x1 < image.width, y1 < image.height]
        distances = np.column_stack((local[:, :2], bounds[2:] - local[:, 2:]))
        edge_flags.append(((distances < 3) & internal_edges).any(axis=1))

    xyxy = np.concatenate(boxes)
    scores = np.concatenate(confidences)
    truncated = np.concatenate(edge_flags)
    sources = np.repeat(np.arange(len(boxes)), [len(box) for box in boxes])
    areas = (xyxy[:, 2:] - xyxy[:, :2]).prod(axis=1)
    edge_rows = np.flatnonzero(truncated)

    split_bands = high_threshold is not None and high_threshold > threshold
    edge_overlap = _box_intersections(xyxy[edge_rows], xyxy)
    covered = (edge_overlap >= 0.70 * areas[edge_rows, None]) & (sources[edge_rows, None] != sources)
    covered &= ~truncated | (areas > areas[edge_rows, None])
    if split_bands:
        covered &= (scores[edge_rows, None] < high_threshold) | (scores >= high_threshold)
    keep_edges = np.ones(len(xyxy), dtype=bool)
    keep_edges[edge_rows] = ~covered.any(axis=1)
    xyxy, scores, areas = xyxy[keep_edges], scores[keep_edges], areas[keep_edges]

    if merge:
        import torch
        from torchvision.ops import nms

        keep = nms(torch.from_numpy(xyxy), torch.from_numpy(scores), nms_iou).numpy()
        if split_bands:
            high_mask = scores[keep] >= high_threshold
            high_keep = keep[high_mask]
            high_keep = high_keep[_nested_box_keep(xyxy[high_keep], scores[high_keep])]
            low_keep = keep[~high_mask]
            low_keep = low_keep[_nested_box_keep(xyxy[low_keep], scores[low_keep])]
            low_keep = _suppress_covered_low_boxes(xyxy, areas, high_keep, low_keep)
            keep = np.concatenate((high_keep, low_keep))
        else:
            keep = keep[_nested_box_keep(xyxy[keep], scores[keep])]
    else:
        keep = np.arange(len(xyxy))

    retained = xyxy[keep]
    full_boxes = boxes[0][confidences[0] >= high_threshold] if split_bands else boxes[0]
    full_areas = (full_boxes[:, 2:] - full_boxes[:, :2]).prod(axis=1)
    overlaps = _box_intersections(retained, full_boxes)
    union = areas[keep, None] + full_areas - overlaps
    minimum = np.minimum(areas[keep, None], full_areas)
    from_full_frame = ((overlaps >= 0.35 * union) | (overlaps >= 0.65 * minimum)).any(axis=1)
    points = box_centers(retained)
    return (
        FramePoints(
            points.xy,
            points.variance_xy,
            points.radius,
            retained[:, 2:] - retained[:, :2],
            scores[keep],
            from_full_frame,
        ),
        {
            "sahi_slices": len(slices),
            "full_frame_boxes": len(boxes[0]),
            "edge_box_rejections": int((~keep_edges).sum()),
            "boxes_before_nms": len(xyxy),
        },
    )
