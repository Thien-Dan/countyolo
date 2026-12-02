"""CLI to run CountFast on a single video file or directory of image frames."""

import argparse
import json
from pathlib import Path

from .config import CountFastConfig
from .pipeline import run_countfast_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Count objects in a video with CountFast (no SAM 2.1).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Input MP4/AVI/MOV video file")
    source.add_argument("--frames", type=Path, help="Directory containing sequential JPEG/PNG frames")
    parser.add_argument("--prompt", required=True, help="Text class prompt, e.g. 'person', 'penguin'")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/countfast/single"), help="Output directory")
    parser.add_argument("--device", default=None, help="PyTorch device, e.g. cuda:0 (default: cuda:0)")
    parser.add_argument("--fps", type=float, default=0.0, help="Target sampling FPS for --video (0 = native FPS)")
    parser.add_argument("--downsample", type=float, default=1.0, help="Frame stride factor (default: 1.0)")
    parser.add_argument("--base-checkpoint", default=None, help="Path to base OVDQUO LVIS checkpoint")
    parser.add_argument("--checkpoint", default=None, help="Path to tuned OV-DQUO v2 checkpoint")
    parser.add_argument("--clip-checkpoint", default=None, help="Optional local EVA02-CLIP safetensors path")
    parser.add_argument("--threshold", type=float, default=None, help="Primary detector threshold (default: 0.26)")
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
    parser.add_argument("--save-video", action="store_true", help="Render annotated MP4 output")
    parser.add_argument("--check", action="store_true", help="Validate configuration and print JSON without running")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = CountFastConfig.from_env(
        base_checkpoint=args.base_checkpoint,
        checkpoint=args.checkpoint,
        clip_checkpoint=args.clip_checkpoint,
        threshold=args.threshold,
        use_sahi=args.use_sahi,
        clip_verify=False if args.no_clip_verify else None,
        device=args.device,
    )
    if args.check:
        print(
            json.dumps(
                {
                    "config": cfg.to_dict(),
                    "video": str(args.video) if args.video else None,
                    "frames": str(args.frames) if args.frames else None,
                    "prompt": args.prompt,
                    "output_dir": str(args.output_dir),
                },
                indent=2,
            ),
            flush=True,
        )
        return
    run_countfast_video(
        args.prompt,
        cfg,
        frames_dir=args.frames,
        video_path=args.video,
        output_dir=args.output_dir,
        downsample_factor=args.downsample,
        target_fps=args.fps,
        save_video=args.save_video,
    )


if __name__ == "__main__":
    main()
