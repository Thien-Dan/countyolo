"""Portable configuration for CountFast (`sahi-cmc-box-final` defaults, zero hardcoded local paths)."""

import math
import os
from dataclasses import asdict, dataclass


@dataclass
class CountFastConfig:
    """Hyperparameters matching the finalized SAM-free CountFast pipeline."""

    # Stage 1: OV-DQUO v2 + 2x2 SAHI
    base_checkpoint: str = "checkpoints/OVDQUO_ViT-L14_LVIS.pth"
    checkpoint: str = "checkpoints/ov_dquo_v2_vitl14_mm_ep12_fullval10.85.pth"
    clip_checkpoint: str = ""  # Empty -> auto-detect local safetensors or use open_clip 'merged2b_s6b_b61k'
    resolution: int = 672
    threshold: float = 0.26
    low_score_threshold: float = 0.15
    use_sahi: bool = True
    sahi_grid: tuple[int, int] = (2, 2)
    sahi_overlap: float = 0.20
    nms_iou: float = 0.50
    fallback_detector_floor: float = 0.14
    fallback_max_frame_coverage: float = 0.20
    fallback_max_high_ratio: float = 0.06
    fallback_min_low_per_frame: float = 10.0

    # Stage 2: Online CMC-Box Tracker
    window: int = 3
    max_distance: float = 50.0
    max_age: int = 12
    cmc_enabled: bool = True

    # Stage 3: Sparse ROI-DINOv2 + Zero-Shot EVA02-CLIP Verification + Global Stitching
    dinov2_model: str = "facebook/dinov2-small"
    dinov2_revision: str = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    semantic_filter: bool = True
    min_anchor_count: int = 2
    clip_verify: bool = True
    clip_verify_neg_floor: float = 0.24
    clip_verify_margin: float = 0.03
    stitch_distance_ratio: float = 0.50
    revisit_stitch: bool = True
    fallback_min_cosine: float = 0.80

    # Runtime
    device: str = "cuda:0"
    seed: int = 42

    @classmethod
    def from_env(cls, **overrides) -> "CountFastConfig":
        """Build a config allowing env overrides (COUNTFAST_BASE_CKPT, COUNTFAST_TUNED_CKPT, COUNTFAST_CLIP_CKPT)."""
        cfg = cls(
            base_checkpoint=os.environ.get("COUNTFAST_BASE_CKPT", cls.base_checkpoint),
            checkpoint=os.environ.get("COUNTFAST_TUNED_CKPT", cls.checkpoint),
            clip_checkpoint=os.environ.get("COUNTFAST_CLIP_CKPT", cls.clip_checkpoint),
            device=os.environ.get("COUNTFAST_DEVICE", cls.device),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg.validate()

    def validate(self) -> "CountFastConfig":
        if not self.base_checkpoint.strip() or not self.checkpoint.strip():
            raise ValueError("base_checkpoint and checkpoint must be nonempty paths")
        if self.resolution <= 0 or self.resolution % 14:
            raise ValueError("resolution must be a positive multiple of 14")
        if not 0.0 <= self.low_score_threshold <= self.threshold <= 1.0:
            raise ValueError("Thresholds must satisfy 0 <= low_score_threshold <= threshold <= 1")
        if not 0.0 <= self.fallback_detector_floor <= 1.0:
            raise ValueError("fallback_detector_floor must be in [0, 1]")
        if type(self.use_sahi) is not bool:
            raise ValueError("use_sahi must be a boolean")
        if len(self.sahi_grid) != 2 or any(int(x) < 1 for x in self.sahi_grid):
            raise ValueError("sahi_grid must contain two positive integers")
        if not 0.0 <= self.sahi_overlap < 1.0 or not 0.0 <= self.nms_iou <= 1.0:
            raise ValueError("sahi_overlap must be in [0, 1) and nms_iou in [0, 1]")
        if self.window < 1 or self.max_age < 0 or self.max_distance <= 0.0:
            raise ValueError("Invalid Stage-2 tracker window, max_age, or max_distance")
        if not 0.0 <= self.clip_verify_neg_floor <= 1.0:
            raise ValueError("clip_verify_neg_floor must be in [0, 1]")
        if not math.isfinite(self.clip_verify_margin) or not -1.0 <= self.clip_verify_margin <= 1.0:
            raise ValueError("clip_verify_margin must be in [-1, 1]")
        if self.min_anchor_count < 2:
            raise ValueError("min_anchor_count must be at least 2")
        return self

    def to_dict(self) -> dict:
        return asdict(self)
