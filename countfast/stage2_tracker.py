"""Stage 2 (SAM-free): CMC-aware two-stage online box tracker (BoT-SORT / ByteTrack / OC-SORT)."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .stage3_identity import _solve_assignment
from .types import BoxDistanceScale, FramePoints, TrackedFrame

_F_MAT = np.eye(8, dtype=np.float64)
_F_MAT[0:4, 4:8] = np.eye(4, dtype=np.float64)


def _identity_affine() -> NDArray[np.float64]:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def estimate_camera_affines(
    frame_paths: list[Path],
    size_wh: tuple[int, int],
    *,
    enabled: bool = True,
    max_side: int = 640,
) -> tuple[list[NDArray[np.float64]], float]:
    """Estimate per-frame 4-DoF partial affine camera motion via sparse Lucas-Kanade optical flow."""
    count = len(frame_paths)
    if not enabled or count <= 1:
        return [_identity_affine() for _ in range(count)], 0.0
    try:
        import cv2
    except ImportError:
        return [_identity_affine() for _ in range(count)], 0.0

    src_w, src_h = max(int(size_wh[0]), 1), max(int(size_wh[1]), 1)
    scale_f = min(1.0, float(max_side) / float(max(src_w, src_h)))
    diag = max(math.hypot(src_w, src_h), 1.0)
    max_shift = 0.35 * float(max(src_w, src_h))

    def _load_gray(path: Path) -> NDArray[np.uint8] | None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        if scale_f < 1.0:
            new_w = max(8, round(gray.shape[1] * scale_f))
            new_h = max(8, round(gray.shape[0] * scale_f))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return gray

    affines: list[NDArray[np.float64]] = [_identity_affine()]
    shifts: list[float] = []
    prev_gray = _load_gray(frame_paths[0])
    for path in frame_paths[1:]:
        curr_gray = _load_gray(path)
        affine = _identity_affine()
        if prev_gray is not None and curr_gray is not None and prev_gray.shape == curr_gray.shape:
            pts_prev = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=12, blockSize=3
            )
            if pts_prev is not None and len(pts_prev) >= 8:
                pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, curr_gray, pts_prev, None, winSize=(21, 21), maxLevel=3
                )
                if pts_curr is not None and status is not None:
                    good = status.reshape(-1) == 1
                    p0 = pts_prev.reshape(-1, 2)[good]
                    p1 = pts_curr.reshape(-1, 2)[good]
                    finite = np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)
                    p0, p1 = p0[finite], p1[finite]
                    if len(p0) >= 8:
                        mat, inliers = cv2.estimateAffinePartial2D(
                            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=500
                        )
                        if (
                            mat is not None
                            and inliers is not None
                            and np.isfinite(mat).all()
                            and float(inliers.mean()) >= 0.35
                        ):
                            det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
                            zoom = math.sqrt(max(det, 0.0))
                            cand = mat.astype(np.float64, copy=True)
                            cand[:, 2] /= scale_f
                            shift = math.hypot(float(cand[0, 2]), float(cand[1, 2]))
                            if 0.85 <= zoom <= 1.15 and shift <= max_shift:
                                affine = cand
                                shifts.append(shift / diag)
        affines.append(affine)
        prev_gray = curr_gray
    return affines, (float(np.median(shifts)) if shifts else 0.0)


def _box_pair_metrics(
    xy_a: NDArray[np.float64],
    wh_a: NDArray[np.float64],
    xy_b: NDArray[np.float64],
    wh_b: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return pairwise (iou, giou, iom, center_dist, area_ratio) matrices of shape (N, M)."""
    a1, a2 = xy_a - 0.5 * wh_a, xy_a + 0.5 * wh_a
    b1, b2 = xy_b - 0.5 * wh_b, xy_b + 0.5 * wh_b
    inter_low = np.maximum(a1[:, None, :], b1[None, :, :])
    inter_high = np.minimum(a2[:, None, :], b2[None, :, :])
    inter = np.clip(inter_high - inter_low, 0.0, None).prod(axis=-1)
    area_a = np.maximum(wh_a[:, 0] * wh_a[:, 1], 1e-6)[:, None]
    area_b = np.maximum(wh_b[:, 0] * wh_b[:, 1], 1e-6)[None, :]
    union = np.maximum(area_a + area_b - inter, 1e-6)
    iou = inter / union
    iom = inter / np.minimum(area_a, area_b)
    enc_low = np.minimum(a1[:, None, :], b1[None, :, :])
    enc_high = np.maximum(a2[:, None, :], b2[None, :, :])
    enc_area = np.maximum((enc_high - enc_low).prod(axis=-1), 1e-6)
    giou = iou - (enc_area - union) / enc_area
    dist = np.linalg.norm(xy_a[:, None, :] - xy_b[None, :, :], axis=-1)
    area_ratio = np.maximum(area_a / area_b, area_b / area_a)
    return iou, giou, iom, dist, area_ratio


class _BoxKalman:
    """Scale-invariant constant-velocity Kalman filter over [cx, cy, w, h, vx, vy, vw, vh]."""

    __slots__ = ("cov", "mean")

    def __init__(self, xy: NDArray[np.float64], wh: NDArray[np.float64]) -> None:
        w, h = max(float(wh[0]), 1.0), max(float(wh[1]), 1.0)
        self.mean = np.array([float(xy[0]), float(xy[1]), w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        std = np.array(
            [0.10 * w, 0.10 * h, 0.10 * w, 0.10 * h, 0.0625 * w, 0.0625 * h, 0.0625 * w, 0.0625 * h],
            dtype=np.float64,
        )
        self.cov = np.diag(std * std)

    def apply_cmc(self, affine: NDArray[np.float64]) -> None:
        rot = affine[:, :2]
        shift = affine[:, 2]
        det = float(rot[0, 0] * rot[1, 1] - rot[0, 1] * rot[1, 0])
        scale = math.sqrt(max(det, 1e-6))
        self.mean[:2] = rot @ self.mean[:2] + shift
        self.mean[2:4] = np.maximum(self.mean[2:4] * scale, 1.0)
        self.mean[4:6] = rot @ self.mean[4:6]
        self.mean[6:8] *= scale
        transform = np.zeros((8, 8), dtype=np.float64)
        transform[0:2, 0:2] = rot
        transform[2, 2] = scale
        transform[3, 3] = scale
        transform[4:6, 4:6] = rot
        transform[6, 6] = scale
        transform[7, 7] = scale
        self.cov = transform @ self.cov @ transform.T

    def predict(self, *, is_missed: bool) -> None:
        if is_missed:
            self.mean[6:8] = 0.0
            self.mean[4:6] *= 0.85
        w, h = max(float(self.mean[2]), 1.0), max(float(self.mean[3]), 1.0)
        std = np.array(
            [0.05 * w, 0.05 * h, 0.05 * w, 0.05 * h, 0.00625 * w, 0.00625 * h, 0.00625 * w, 0.00625 * h],
            dtype=np.float64,
        )
        self.mean = _F_MAT @ self.mean
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)
        self.cov = _F_MAT @ self.cov @ _F_MAT.T + np.diag(std * std)

    def update(self, xy: NDArray[np.float64], wh: NDArray[np.float64]) -> None:
        w_s, h_s = max(float(self.mean[2]), 1.0), max(float(self.mean[3]), 1.0)
        meas_std = np.array([0.05 * w_s, 0.05 * h_s, 0.05 * w_s, 0.05 * h_s], dtype=np.float64)
        innovation_cov = self.cov[:4, :4] + np.diag(meas_std * meas_std)
        gain = np.linalg.solve(innovation_cov, self.cov[:4, :]).T
        z = np.array([float(xy[0]), float(xy[1]), max(float(wh[0]), 1.0), max(float(wh[1]), 1.0)])
        self.mean = self.mean + gain @ (z - self.mean[:4])
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)
        self.cov = self.cov - gain @ self.cov[:4, :]


@dataclass
class _CMCTrack:
    identity: int
    kf: _BoxKalman
    last_obs_xy: NDArray[np.float64]
    last_obs_frame: int
    distance_limit: float
    pending: list[tuple[int, int]] = field(default_factory=list)
    confirmed: bool = False
    missed: int = 0
    hits: int = 1


def _match_stage(
    tracks: list[_CMCTrack],
    det_xy: NDArray[np.float64],
    det_wh: NDArray[np.float64],
    *,
    strict: bool = False,
    is_tentative: bool = False,
) -> dict[int, int]:
    if not tracks or not len(det_xy):
        return {}
    trk_xy = np.stack([t.kf.mean[:2] for t in tracks], axis=0)
    trk_wh = np.stack([t.kf.mean[2:4] for t in tracks], axis=0)
    trk_limits = np.asarray(
        [
            t.distance_limit * (1.0 if is_tentative else (1.0 + 0.08 * min(t.missed, 4)))
            for t in tracks
        ],
        dtype=np.float64,
    )
    limits = trk_limits[:, None]
    missed = np.asarray([t.missed for t in tracks], dtype=np.int64)[:, None]
    iou, _, _, dist, area_ratio = _box_pair_metrics(trk_xy, trk_wh, det_xy, det_wh)
    if strict:
        # ByteTrack Pass 2: low-score recovery requires genuine spatial overlap.
        allowed = (dist <= 0.75 * limits) & (iou >= 0.20) & (area_ratio <= 2.0)
    elif is_tentative:
        allowed = (dist <= limits) & ((iou >= 0.15) | (area_ratio <= 2.2))
    else:
        near_factor = np.where(missed >= 2, 0.70, 1.0)
        allowed = ((dist <= near_factor * limits) & ((iou >= 0.15) | (area_ratio <= 2.5))) | (
            (iou >= 0.30) & (area_ratio <= 2.2)
        )
    if not allowed.any():
        return {}
    norm_dist = np.minimum(dist / np.maximum(limits, 1e-6), 1.0)
    norm_scale = np.minimum(np.maximum(area_ratio - 1.0, 0.0) / 1.5, 1.0)
    costs = np.clip(0.45 * (1.0 - iou) + 0.40 * norm_dist + 0.15 * norm_scale, 0.0, 1.0)
    return _solve_assignment(costs, allowed)


def _select_points(frame: FramePoints, indices: list[int]) -> FramePoints:
    return frame.select(np.asarray(indices, dtype=np.int64))


def track_cmc_boxes(
    frames: list[FramePoints],
    window: int,
    max_distance: float,
    *,
    high_threshold: float,
    low_threshold: float | None = None,
    max_age: int = 12,
    distance_scale: BoxDistanceScale | None = None,
    affines: list[NDArray[np.float64]] | None = None,
) -> tuple[list[TrackedFrame], dict[str, int]]:
    """Run CMC-aware two-stage online box tracking and return temporally confirmed tracks."""
    if window < 1:
        raise ValueError("window must be at least 1")
    if max_age < 0:
        raise ValueError("max_age must be nonnegative")
    if not frames:
        return [], {"confirmed_tracks": 0, "low_score_recoveries": 0, "birth_suppressions": 0}

    use_low = low_threshold is not None and low_threshold < high_threshold
    emitted: list[list[tuple[int, int]]] = [[] for _ in frames]
    active: list[_CMCTrack] = []
    next_id = 1
    low_recoveries = 0
    birth_suppressions = 0

    def _limits(wh: NDArray[np.float32]) -> NDArray[np.float64]:
        if distance_scale is not None and len(wh):
            return np.maximum(distance_scale.radii(max_distance, wh), 1.0)
        return np.full(len(wh), float(max_distance), dtype=np.float64)

    def _apply_match(
        track: _CMCTrack,
        frame_idx: int,
        raw_idx: int,
        xy: NDArray[np.float64],
        wh: NDArray[np.float64],
        lim: float,
    ) -> None:
        gap = frame_idx - track.last_obs_frame
        track.kf.update(xy, wh)
        if gap >= 2:
            obs_vel = (xy - track.last_obs_xy) / float(gap)
            diag = max(float(np.linalg.norm(wh)), 1.0)
            speed = float(np.linalg.norm(obs_vel))
            if speed > 0.5 * diag:
                obs_vel = obs_vel * (0.5 * diag / speed)
            track.kf.mean[4:6] = 0.5 * track.kf.mean[4:6] + 0.5 * obs_vel
        track.last_obs_xy = xy.copy()
        track.last_obs_frame = frame_idx
        track.distance_limit = lim
        track.missed = 0
        track.hits += 1
        if track.confirmed:
            emitted[frame_idx].append((raw_idx, track.identity))
        else:
            track.pending.append((frame_idx, raw_idx))
            if track.hits >= window:
                track.confirmed = True
                for p_frame, p_idx in track.pending:
                    emitted[p_frame].append((p_idx, track.identity))
                track.pending.clear()

    for t, frame in enumerate(frames):
        affine = affines[t] if affines is not None and t < len(affines) else _identity_affine()
        rot, shift = affine[:, :2], affine[:, 2]
        for track in active:
            track.kf.apply_cmc(affine)
            track.last_obs_xy = rot @ track.last_obs_xy + shift
            track.kf.predict(is_missed=track.missed > 0)

        n_det = len(frame.xy)
        if n_det == 0:
            next_active = []
            for track in active:
                if track.confirmed:
                    track.missed += 1
                    if track.missed <= max_age:
                        next_active.append(track)
            active = next_active
            continue

        scores = (
            frame.scores.astype(np.float64)
            if frame.scores is not None
            else np.ones(n_det, dtype=np.float64)
        )
        wh_f32 = (
            frame.box_wh.astype(np.float32)
            if frame.box_wh is not None
            else np.full((n_det, 2), 16.0, dtype=np.float32)
        )
        xy_all = frame.xy.astype(np.float64)
        wh_all = np.maximum(wh_f32.astype(np.float64), 1.0)
        lim_all = _limits(wh_f32)

        if use_low:
            high_idx = np.flatnonzero(scores >= high_threshold)
            low_idx = np.flatnonzero((scores >= float(low_threshold)) & (scores < high_threshold))
        else:
            high_idx = np.arange(n_det, dtype=np.int64)
            low_idx = np.empty(0, dtype=np.int64)

        confirmed_tracks = [trk for trk in active if trk.confirmed]
        tentative_tracks = [trk for trk in active if not trk.confirmed]

        # Pass 1: confirmed tracks <-> high-score detections.
        m1 = _match_stage(confirmed_tracks, xy_all[high_idx], wh_all[high_idx], strict=False, is_tentative=False)
        matched_conf_rows = set(m1.keys())
        used_high_cols = set(m1.values())
        matched_boxes_xy: list[NDArray[np.float64]] = []
        matched_boxes_wh: list[NDArray[np.float64]] = []
        for r, c in m1.items():
            raw_i = int(high_idx[c])
            _apply_match(confirmed_tracks[r], t, raw_i, xy_all[raw_i], wh_all[raw_i], float(lim_all[raw_i]))
            matched_boxes_xy.append(xy_all[raw_i])
            matched_boxes_wh.append(wh_all[raw_i])

        # Pass 2 (ByteTrack): recently seen unmatched confirmed tracks <-> low-score detections.
        unmatched_conf = [
            confirmed_tracks[r] for r in range(len(confirmed_tracks)) if r not in matched_conf_rows
        ]
        rescued_ids: set[int] = set()
        if use_low and len(low_idx) and unmatched_conf:
            eligible = [trk for trk in unmatched_conf if trk.missed <= 3]
            m2 = _match_stage(eligible, xy_all[low_idx], wh_all[low_idx], strict=True, is_tentative=False)
            for r, c in m2.items():
                trk = eligible[r]
                raw_i = int(low_idx[c])
                _apply_match(trk, t, raw_i, xy_all[raw_i], wh_all[raw_i], float(lim_all[raw_i]))
                rescued_ids.add(trk.identity)
                low_recoveries += 1
                matched_boxes_xy.append(xy_all[raw_i])
                matched_boxes_wh.append(wh_all[raw_i])

        # Pass 3: tentative tracks <-> remaining high-score detections.
        rem_high = np.asarray(
            [high_idx[c] for c in range(len(high_idx)) if c not in used_high_cols], dtype=np.int64
        )
        m3 = _match_stage(tentative_tracks, xy_all[rem_high], wh_all[rem_high], strict=False, is_tentative=True)
        matched_tent_rows = set(m3.keys())
        used_rem_cols = set(m3.values())
        for r, c in m3.items():
            raw_i = int(rem_high[c])
            _apply_match(tentative_tracks[r], t, raw_i, xy_all[raw_i], wh_all[raw_i], float(lim_all[raw_i]))
            matched_boxes_xy.append(xy_all[raw_i])
            matched_boxes_wh.append(wh_all[raw_i])

        next_active: list[_CMCTrack] = []
        for r, trk in enumerate(confirmed_tracks):
            if r in matched_conf_rows or trk.identity in rescued_ids:
                next_active.append(trk)
            else:
                trk.missed += 1
                if trk.missed <= max_age:
                    next_active.append(trk)
        for r, trk in enumerate(tentative_tracks):
            if r in matched_tent_rows:
                next_active.append(trk)

        # Births: only from remaining unmatched high-score detections, suppressing duplicates.
        birth_candidates = [int(rem_high[c]) for c in range(len(rem_high)) if c not in used_rem_cols]
        if birth_candidates:
            birth_candidates.sort(key=lambda i: (-float(scores[i]), i))
            for raw_i in birth_candidates:
                if matched_boxes_xy:
                    ref_xy = np.stack(matched_boxes_xy, axis=0)
                    ref_wh = np.stack(matched_boxes_wh, axis=0)
                    iou, _, iom, _, ar = _box_pair_metrics(
                        xy_all[raw_i : raw_i + 1], wh_all[raw_i : raw_i + 1], ref_xy, ref_wh
                    )
                    if bool(((iou[0] >= 0.55) | ((iom[0] >= 0.75) & (ar[0] <= 2.2))).any()):
                        birth_suppressions += 1
                        continue
                trk = _CMCTrack(
                    identity=next_id,
                    kf=_BoxKalman(xy_all[raw_i], wh_all[raw_i]),
                    last_obs_xy=xy_all[raw_i].copy(),
                    last_obs_frame=t,
                    distance_limit=float(lim_all[raw_i]),
                    pending=[] if window == 1 else [(t, raw_i)],
                    confirmed=window == 1,
                )
                if window == 1:
                    emitted[t].append((raw_i, trk.identity))
                next_id += 1
                next_active.append(trk)
                matched_boxes_xy.append(xy_all[raw_i])
                matched_boxes_wh.append(wh_all[raw_i])

        active = next_active

    id_remap: dict[int, int] = {}
    output: list[TrackedFrame] = []
    for frame, pairs in zip(frames, emitted):
        pairs.sort(key=lambda item: item[0])
        indices = [raw_i for raw_i, _ in pairs]
        mapped_ids = []
        for _, tid in pairs:
            if tid not in id_remap:
                id_remap[tid] = len(id_remap) + 1
            mapped_ids.append(id_remap[tid])
        output.append(
            TrackedFrame(
                points=_select_points(frame, indices),
                trajectory_ids=np.asarray(mapped_ids, dtype=np.int64),
            )
        )
    return output, {
        "confirmed_tracks": len(id_remap),
        "low_score_recoveries": low_recoveries,
        "birth_suppressions": birth_suppressions,
    }
