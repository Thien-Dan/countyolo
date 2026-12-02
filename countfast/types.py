"""Array-backed point and box detections in source-frame coordinates."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BoxDistanceScale:
    """Convert distances calibrated at 640 px to source pixels and sampled time."""

    image_width: int
    downsample_factor: float

    def radii(self, base: float, box_wh: NDArray[np.float32]) -> NDArray[np.float64]:
        resolution = self.image_width / 640.0
        # Normalize box diagonals to the reference resolution to avoid double scaling.
        diagonals_at_640 = np.linalg.norm(box_wh, axis=1) / resolution
        object_scale = np.minimum(diagonals_at_640 / 128.0, 2.0)
        return (
            base * object_scale.astype(np.float64) * resolution * math.sqrt(max(1.0, self.downsample_factor))
        )


@dataclass(frozen=True)
class FramePoints:
    xy: NDArray[np.float32]  # [N, 2], source (x, y) pixels
    variance_xy: NDArray[np.float32]  # [N, 2], pixels squared; NaN when unavailable
    radius: NDArray[np.float32]  # [N], source pixels; zero when unavailable
    box_wh: NDArray[np.float32] | None = None  # [N, 2], detector box width/height
    scores: NDArray[np.float32] | None = None  # [N], detector confidence
    from_full_frame: NDArray[np.bool_] | None = None  # [N], evidence from full-frame pass

    def select(self, indices: NDArray) -> "FramePoints":
        return FramePoints(
            self.xy[indices],
            self.variance_xy[indices],
            self.radius[indices],
            self.box_wh[indices] if self.box_wh is not None else None,
            self.scores[indices] if self.scores is not None else None,
            self.from_full_frame[indices] if self.from_full_frame is not None else None,
        )


@dataclass(frozen=True)
class TrackedFrame:
    points: FramePoints
    trajectory_ids: NDArray[np.int64]  # [N], local Stage-2 track IDs
