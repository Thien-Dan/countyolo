"""Portable benchmark evaluation CLI for CountFast (VideoCount & generic/TAO manifests)."""

import argparse
import json
import math
import os
from pathlib import Path

from video.eval_common import DATASETS, atomic_json, cases

from .config import CountFastConfig
from .pipeline import ModelPool, run_countfast_video


def _load_manifest_rows(manifest_path: Path, frames_root: Path | None) -> list[dict]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = (
        raw
        if isinstance(raw, list)
        else raw.get("samples", raw.get("rows", raw.get("cases", raw.get("predictions", []))))
    )
    base_dir = frames_root.resolve() if frames_root is not None else manifest_path.resolve().parent
    rows: list[dict] = []
    for idx, row in enumerate(items):
        frames_entry = row.get("frames")
        resolved_frames: list[Path] | None = None
        frames_dir: Path | None = None
        if isinstance(frames_entry, list):
            resolved_frames = [
                p if p.is_absolute() else (base_dir / p) for p in (Path(x) for x in frames_entry)
            ]
        elif isinstance(frames_entry, str) and frames_entry:
            cand = Path(frames_entry)
            frames_dir = cand if cand.is_absolute() else (base_dir / cand)
        else:
            raise ValueError(f"Unsupported 'frames' field in manifest row {idx}")
        rows.append(
            {
                "dataset": str(row.get("dataset", "custom")),
                "video": str(row.get("video", f"video_{idx:03d}")),
                "prompt": str(row["prompt"]),
                "ground_truth": int(row.get("ground_truth", row.get("gt", 0))),
                "downsample": float(row.get("downsample_factor", row.get("downsample", 1.0))),
                "convert_to_rgb": bool(row.get("convert_to_rgb", False)),
                "frames_dir": frames_dir,
                "frame_paths": resolved_frames,
            }
        )
    return rows


def _load_videocount_rows(data_root: Path, datasets: list[str]) -> list[dict]:
    rows: list[dict] = []
    for ds in datasets:
        for row in cases(data_root, ds):
            rows.append(
                {
                    "dataset": ds,
                    "video": row["video"],
                    "prompt": row["text"],
                    "ground_truth": int(row["gt"]),
                    "downsample": float(row["downsample"]),
                    "convert_to_rgb": ds == "crystals",
                    "frames_dir": None,
                    "frame_paths": [Path(p) for p in row["frames"]],
                }
            )
    return rows


def _compute_metrics(preds: list[dict]) -> dict[str, float | int]:
    if not preds:
        return {"samples": 0, "mae": 0.0, "rmse": 0.0, "bias": 0.0, "total_seconds": 0.0, "avg_seconds": 0.0}
    errs = [int(p["prediction"]) - int(p["ground_truth"]) for p in preds]
    secs = [float(p.get("seconds", {}).get("total", 0.0)) for p in preds]
    n = len(errs)
    return {
        "samples": n,
        "mae": sum(abs(e) for e in errs) / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
        "bias": sum(errs) / n,
        "total_seconds": sum(secs),
        "avg_seconds": sum(secs) / n,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate CountFast across VideoCount or manifest benchmarks.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to VideoCount root (defaults to $VIDEOCOUNT_ROOT or data/VideoCount)",
    )
    source.add_argument("--manifest", type=Path, default=None, help="JSON manifest for custom/TAO benchmark")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASETS.keys()),
        default=["mot20", "penguins", "crystals"],
        help="VideoCount datasets to evaluate when using --data-root",
    )
    parser.add_argument("--frames-root", type=Path, default=None, help="Base dir for relative paths in --manifest")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval/countfast"), help="Output directory")
    parser.add_argument("--device", default=None, help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--base-checkpoint", default=None, help="Path to base OVDQUO LVIS checkpoint")
    parser.add_argument("--checkpoint", default=None, help="Path to tuned OV-DQUO v2 checkpoint")
    parser.add_argument("--clip-checkpoint", default=None, help="Optional local EVA02-CLIP safetensors path")
    sahi_group = parser.add_mutually_exclusive_group()
    sahi_group.add_argument(
        "--sahi",
        dest="use_sahi",
        action="store_const",
        const=True,
        default=None,
        help="Enable Stage-1 SAHI 2x2 slicing (default)",
    )
    sahi_group.add_argument(
        "--no-sahi",
        dest="use_sahi",
        action="store_const",
        const=False,
        help="Disable Stage-1 SAHI slicing (full-frame only)",
    )
    parser.add_argument("--no-clip-verify", action="store_true", help="Disable Stage-3 Zero-Shot CLIP verifier")
    parser.add_argument("--save-video", action="store_true", help="Also render MP4 visualizations per sample")
    parser.add_argument("--resume", action="store_true", help="Skip clips already recorded in state.json")
    parser.add_argument("--check", action="store_true", help="Validate config/arguments without running models")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = CountFastConfig.from_env(
        base_checkpoint=args.base_checkpoint,
        checkpoint=args.checkpoint,
        clip_checkpoint=args.clip_checkpoint,
        use_sahi=args.use_sahi,
        clip_verify=False if args.no_clip_verify else None,
        device=args.device,
    )
    data_root = args.data_root or Path(os.environ.get("VIDEOCOUNT_ROOT", "data/VideoCount"))

    if args.check:
        print(
            json.dumps(
                {
                    "config": cfg.to_dict(),
                    "manifest": str(args.manifest) if args.manifest else None,
                    "data_root": str(data_root) if args.manifest is None else None,
                    "datasets": args.datasets if args.manifest is None else None,
                    "output_dir": str(args.output_dir),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    rows = (
        _load_manifest_rows(args.manifest, args.frames_root)
        if args.manifest is not None
        else _load_videocount_rows(data_root, args.datasets)
    )
    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "state.json"

    completed: dict[str, dict] = {}
    if args.resume and state_path.is_file():
        completed = json.loads(state_path.read_text(encoding="utf-8")).get("predictions", {})

    print(
        f"CountFast Eval | pairs={len(rows)} | resumed={len(completed)} | output={out_root}",
        flush=True,
    )
    pool = ModelPool(cfg)
    results: list[dict] = []
    for idx, row in enumerate(rows):
        key = f"{idx:05d}:{row['dataset']}:{row['video']}:{row['prompt']}"
        if key in completed:
            results.append(completed[key])
            continue
        sample_dir = out_root / f"sample-{idx:05d}"
        print(
            f"Eval | pair {idx + 1}/{len(rows)} | {row['dataset']}/{row['video']} | prompt={row['prompt']}",
            flush=True,
        )
        pred = run_countfast_video(
            row["prompt"],
            cfg,
            frames_dir=row["frames_dir"],
            frame_paths=row["frame_paths"],
            output_dir=sample_dir,
            downsample_factor=row["downsample"],
            convert_to_rgb=row["convert_to_rgb"],
            save_video=args.save_video,
            gt=row["ground_truth"],
            model_pool=pool,
        )
        record = {
            "dataset": row["dataset"],
            "video": row["video"],
            "prompt": row["prompt"],
            "ground_truth": row["ground_truth"],
            "prediction": pred["prediction"],
            "frames": pred["frames"],
            "seconds": pred["seconds"],
            "output_dir": str(sample_dir),
        }
        results.append(record)
        completed[key] = record
        atomic_json(state_path, {"config": cfg.to_dict(), "predictions": completed})

    per_dataset = {
        ds: _compute_metrics([r for r in results if r["dataset"] == ds])
        for ds in sorted({r["dataset"] for r in results})
    }
    summary = {
        "metrics": _compute_metrics(results),
        "per_dataset": per_dataset,
        "predictions": results,
        "config": cfg.to_dict(),
    }
    atomic_json(out_root / "results.json", summary)
    print(json.dumps(per_dataset, indent=2), flush=True)


if __name__ == "__main__":
    main()
