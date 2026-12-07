"""Unit tests for the portable SAM-free CountFast package."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from PIL import Image

from countfast.config import CountFastConfig
from countfast.pipeline import _seed_all
from countfast.eval_benchmark import build_parser as build_eval_parser
from countfast.run import build_parser as build_run_parser
from countfast.stage1_sahi import (
    _nested_box_keep,
    _suppress_covered_low_boxes,
    detect_sahi_points,
    slice_regions,
)
from countfast.stage2_tracker import track_cmc_boxes
from countfast.stage3_identity import (
    _score_clip_embeddings,
    _TrackEntry,
    finalize_identities,
)
from countfast.types import FramePoints


@pytest.mark.parametrize(('requested', 'expected'), [('cuda', 'cuda:1'), ('cuda:0', 'cuda:0'), ('cpu', 'cpu')])
def test_device_selection_resolves_unspecified_cuda_index(monkeypatch, requested, expected):
    import torch
    selected = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: selected.append(str(device)))
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', lambda seed: None)
    assert str(_seed_all(42, requested)) == expected
    assert selected == ([] if requested == 'cpu' else [expected])


def test_countfast_config_defaults_env_and_validation(monkeypatch) -> None:
    cfg = CountFastConfig()
    assert cfg.validate() is cfg
    assert cfg.threshold == 0.26
    assert cfg.low_score_threshold == 0.15
    assert cfg.use_sahi is True
    assert cfg.sahi_grid == (2, 2)
    assert cfg.window == 3
    assert cfg.max_age == 12
    assert cfg.clip_verify is True
    assert not any(
        bad in (cfg.base_checkpoint + cfg.checkpoint + cfg.clip_checkpoint)
        for bad in ("/mnt/", "D:\\", "d:\\", "NGUYEN", "Nghia")
    )

    monkeypatch.setenv("COUNTFAST_BASE_CKPT", "custom/base.pth")
    monkeypatch.setenv("COUNTFAST_TUNED_CKPT", "custom/tuned.pth")
    monkeypatch.setenv("COUNTFAST_DEVICE", "cuda:1")
    env_cfg = CountFastConfig.from_env()
    assert env_cfg.base_checkpoint == "custom/base.pth"
    assert env_cfg.checkpoint == "custom/tuned.pth"
    assert env_cfg.device == "cuda:1"

    with pytest.raises(ValueError, match="multiple of 14"):
        CountFastConfig(resolution=640).validate()
    with pytest.raises(ValueError, match="Thresholds"):
        CountFastConfig(threshold=0.10, low_score_threshold=0.20).validate()
    with pytest.raises(ValueError, match="use_sahi"):
        CountFastConfig(use_sahi="no").validate()  # type: ignore[arg-type]


def test_stage1_sahi_helpers_suppress_covered_low_and_nested_group() -> None:
    regions = slice_regions((1000, 800), 2, 2, 0.20)
    assert len(regions) == 4
    assert regions[0][:2] == (0, 0) and regions[-1][2:] == (1000, 800)

    # Low box heavily covered by high box should be suppressed; distant distinct low box is kept.
    xyxy = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [1.0, 1.0, 21.0, 21.0],
            [100.0, 100.0, 120.0, 120.0],
        ],
        dtype=np.float32,
    )
    areas = (xyxy[:, 2:] - xyxy[:, :2]).prod(axis=1)
    kept_low = _suppress_covered_low_boxes(xyxy, areas, np.array([0], dtype=np.intp), np.array([1, 2], dtype=np.intp))
    assert kept_low.tolist() == [2]

    # Parent group box enclosing two distinct child boxes should be suppressed.
    group_xyxy = np.array(
        [
            [0.0, 0.0, 100.0, 50.0],
            [5.0, 5.0, 45.0, 45.0],
            [55.0, 5.0, 95.0, 45.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.85, 0.80, 0.80], dtype=np.float32)
    assert _nested_box_keep(group_xyxy, scores).tolist() == [False, True, True]


def test_stage2_tracker_cmc_recovery_and_zero_iou_rejection() -> None:
    # Object 1 moves with +40 px/frame camera pan, dips to score=0.18 on frame 3 -> rescued via Pass 2.
    # Stray zero-IoU low-score neighbor on frame 4 after track exits must NOT hijack Track 1.
    frames = []
    affines = []
    for t in range(6):
        if t in (0, 1, 2, 4, 5):
            x = 50.0 + 40.0 * t
            sc_val = 0.85
        else:
            x = 50.0 + 40.0 * t
            sc_val = 0.18
        xy = np.array([[x, 80.0]], dtype=np.float32)
        wh = np.array([[24.0, 24.0]], dtype=np.float32)
        sc = np.array([sc_val], dtype=np.float32)
        if t == 3:
            # Add a non-overlapping low-score decoy nearby.
            xy = np.vstack([xy, [[x + 45.0, 80.0]]]).astype(np.float32)
            wh = np.vstack([wh, [[24.0, 24.0]]]).astype(np.float32)
            sc = np.hstack([sc, [0.19]]).astype(np.float32)
        frames.append(
            FramePoints(
                xy=xy,
                variance_xy=np.full_like(xy, np.nan),
                radius=np.zeros(len(xy), dtype=np.float32),
                box_wh=wh,
                scores=sc,
            )
        )
        affines.append(np.array([[1.0, 0.0, 0.0 if t == 0 else 40.0], [0.0, 1.0, 0.0]], dtype=np.float64))

    confirmed, stats = track_cmc_boxes(
        frames, window=3, max_distance=25.0, high_threshold=0.26, low_threshold=0.15, max_age=10, affines=affines
    )
    assert stats["confirmed_tracks"] == 1
    assert stats["low_score_recoveries"] == 1
    assert all(fr.trajectory_ids.tolist() == [1] for fr in confirmed)


def test_stage3_clip_verify_guards_and_identity_consolidation() -> None:
    pos = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    neg_win = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    neg_sim = np.array([0.80, 0.0, 0.60, 0.0], dtype=np.float64)
    neg_embs = np.stack([neg_win, neg_sim], axis=0)
    labels = ("a building facade with windows", "a person silhouette")

    track_vecs = {
        1: np.array([0.35, 0.05, 0.0, 0.935], dtype=np.float64),  # genuine target
        2: np.array([0.12, 0.32, 0.0, 0.940], dtype=np.float64),  # window FP -> rejected
        3: np.array([0.12, 0.32, 0.0, 0.940], dtype=np.float64),  # window FP -> rejected
        4: np.array([0.05, 0.12, 0.0, 0.991], dtype=np.float64),  # microscopy OOD -> preserved (< 0.24)
    }
    report = _score_clip_embeddings(track_vecs, pos, neg_embs, labels)
    assert report["active_negatives"] == ["a building facade with windows"]
    assert report["excluded_negatives"] == ["a person silhouette"]
    assert set(report["rejected_ids"].keys()) == {2, 3}

    d_obj = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    d_bg = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    dino_tracks = {
        1: _TrackEntry(d_obj, [0.55, 0.55], roi_embedding=d_obj, start_embedding=d_obj, end_embedding=d_obj),
        2: _TrackEntry(d_bg, [0.95, 0.95], roi_embedding=d_bg, start_embedding=d_bg, end_embedding=d_bg),
        3: _TrackEntry(d_bg, [0.95, 0.95], roi_embedding=d_bg, start_embedding=d_bg, end_embedding=d_bg),
        4: _TrackEntry(d_obj, [0.60, 0.60], roi_embedding=d_obj, start_embedding=d_obj, end_embedding=d_obj),
    }
    frames = [
        {
            "frame_index": f,
            "confirmed": [
                {"object_id": 1, "xy": [10.0, 10.0], "box_wh": [20.0, 20.0], "score": 0.55, "from_full_frame": True},
                {"object_id": 2, "xy": [50.0, 10.0], "box_wh": [20.0, 20.0], "score": 0.95, "from_full_frame": True},
                {"object_id": 3, "xy": [90.0, 10.0], "box_wh": [20.0, 20.0], "score": 0.95, "from_full_frame": True},
                {"object_id": 4, "xy": [130.0, 10.0], "box_wh": [20.0, 20.0], "score": 0.60, "from_full_frame": True},
            ],
        }
        for f in range(3)
    ]

    class _StubAppearance:
        def __init__(self, tracks):
            self.tracks = tracks

    summary = finalize_identities(frames, _StubAppearance(dino_tracks), radius=0.5, clip_verify=report)
    assert summary["prediction"] == 2
    assert set(summary["semantic"]["anchors"]) == {1, 4}


def test_cli_check_modes_work_without_gpu_or_datasets(capsys) -> None:
    from countfast.eval_benchmark import main as eval_main
    from countfast.run import main as run_main

    assert build_run_parser() is not None and build_eval_parser() is not None
    run_main(["--frames", "some_frames", "--prompt", "person", "--no-sahi", "--check"])
    out1 = json.loads(capsys.readouterr().out)
    assert out1["prompt"] == "person"
    assert out1["config"]["clip_verify"] is True
    assert out1["config"]["use_sahi"] is False

    eval_main(["--data-root", "some_videocount", "--datasets", "penguins", "--sahi", "--no-clip-verify", "--check"])
    out2 = json.loads(capsys.readouterr().out)
    assert out2["datasets"] == ["penguins"]
    assert out2["config"]["clip_verify"] is False
    assert out2["config"]["use_sahi"] is True

    # Quick sanity check on image helper import
    assert Image.new("RGB", (8, 8)).size == (8, 8)


def test_detect_sahi_points_can_disable_sahi_slicing() -> None:
    class _FakeDetector:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def detect_with_features(self, pil_image, prompt, threshold=0.26, tile_trigger=400):
            self.calls.append(pil_image.size)
            return {
                "boxes_xyxy": np.array([[2.0, 4.0, 18.0, 24.0]], dtype=np.float32),
                "scores": np.array([0.85], dtype=np.float32),
            }

    image = Image.new("RGB", (100, 80))

    det_on = _FakeDetector()
    _, details_on = detect_sahi_points(image, "person", det_on, 0.26, use_sahi=True, merge=False)
    assert len(det_on.calls) == 5
    assert details_on["sahi_slices"] == 4

    det_off = _FakeDetector()
    pts_off, details_off = detect_sahi_points(image, "person", det_off, 0.26, use_sahi=False, merge=False)
    assert det_off.calls == [(100, 80)]
    assert details_off["sahi_slices"] == 0
    assert len(pts_off.xy) == 1
