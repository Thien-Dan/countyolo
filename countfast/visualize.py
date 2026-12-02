"""Visualization renderer and batch video exporter for CountFast outputs."""

import argparse
import json
import re
from collections import defaultdict, deque
from pathlib import Path


def _color_for_id(identity: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for an object ID."""
    r = (identity * 67 + 40) % 215 + 40
    g = (identity * 131 + 80) % 215 + 40
    b = (identity * 197 + 120) % 215 + 40
    return int(b), int(g), int(r)


def _slug(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return cleaned[-max_len:] if len(cleaned) > max_len else (cleaned or "sample")


def render_countfast_video(
    frame_paths: list[Path],
    payload: dict,
    output_video: Path,
    *,
    prompt: str = "",
    gt: int | None = None,
    fps: float = 3.0,
    trail: int = 8,
    show_rejected: bool = False,
) -> Path:
    """Render tracked bounding boxes, consolidated IDs, motion trails, and count HUD into MP4."""
    import cv2

    if not frame_paths:
        raise ValueError("frame_paths must be nonempty")
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise FileNotFoundError(f"Could not read frame: {frame_paths[0]}")
    height, width = first.shape[:2]

    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_video}")

    identity_info = payload.get("identity") or {}
    id_map = {int(k): int(v) for k, v in identity_info.get("object_id_map", {}).items()}
    clip_rej = {int(k) for k in identity_info.get("clip_verify", {}).get("rejected_ids", {})}
    sem_rej = {int(k) for k in identity_info.get("semantic", {}).get("rejected_ids", {})}
    fb_rej = {int(k) for k in identity_info.get("fallback_rejected_ids", ())}
    all_rej = clip_rej | sem_rej | fb_rej

    frames_records = payload.get("frames", [])
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=max(1, trail)))
    seen_ids: set[int] = set()
    final_pred = identity_info.get("prediction")

    try:
        for idx, path in enumerate(frame_paths):
            img = cv2.imread(str(path))
            if img is None:
                continue
            record = frames_records[idx] if idx < len(frames_records) else {}
            confirmed = record.get("confirmed", ())
            active_now = 0
            for point in confirmed:
                raw_id = point.get("object_id")
                if raw_id is None:
                    continue
                raw_id = int(raw_id)
                is_rejected = raw_id in all_rej
                if is_rejected and not show_rejected:
                    continue
                final_id = id_map.get(raw_id, raw_id)
                cx, cy = float(point["xy"][0]), float(point["xy"][1])
                wh = point.get("box_wh") or [20.0, 20.0]
                bw, bh = float(wh[0]), float(wh[1])
                x1, y1 = round(cx - 0.5 * bw), round(cy - 0.5 * bh)
                x2, y2 = round(cx + 0.5 * bw), round(cy + 0.5 * bh)

                if is_rejected:
                    color = (90, 90, 220)
                    label = f"REJ:{raw_id}"
                else:
                    active_now += 1
                    seen_ids.add(final_id)
                    color = _color_for_id(final_id)
                    label = f"ID:{final_id}"
                    if trail > 0:
                        trails[final_id].append((round(cx), round(cy)))
                        pts = list(trails[final_id])
                        for k in range(1, len(pts)):
                            cv2.line(img, pts[k - 1], pts[k], color, 2, cv2.LINE_AA)

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img,
                    label,
                    (max(0, x1), max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            shown_total = final_pred if final_pred is not None else len(seen_ids)
            hud = f"{prompt} | Frame {idx + 1}/{len(frame_paths)} | Active: {active_now} | Count: {shown_total}"
            if gt is not None:
                hud += f" (GT: {gt})"
            cv2.rectangle(img, (0, 0), (min(width, 14 * len(hud) + 16), 28), (15, 15, 15), -1)
            cv2.putText(img, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()
    return output_video


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Batch-render MP4 visualizations from CountFast eval results.")
    parser.add_argument("--eval-dir", type=Path, required=True, help="Directory with results.json or dataset subdirs")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: <eval-dir>/visualizations)")
    parser.add_argument("--datasets", nargs="+", help="Optional dataset subfolder names to filter")
    parser.add_argument("--fps", type=float, default=3.0, help="Output MP4 FPS (default: 3.0)")
    parser.add_argument("--trail", type=int, default=8, help="Motion trail length in frames")
    parser.add_argument("--show-rejected", action="store_true", help="Also draw filtered/rejected tracks")
    args = parser.parse_args(argv)

    eval_root = args.eval_dir.resolve()
    out_root = (args.output_dir or (eval_root / "visualizations")).resolve()
    bench_dirs = (
        [eval_root]
        if (eval_root / "results.json").is_file()
        else sorted(p for p in eval_root.iterdir() if p.is_dir() and (p / "results.json").is_file())
    )
    if args.datasets:
        wanted = set(args.datasets)
        bench_dirs = [p for p in bench_dirs if p.name in wanted]

    rendered = 0
    for bdir in bench_dirs:
        data = json.loads((bdir / "results.json").read_text(encoding="utf-8"))
        for idx, row in enumerate(data.get("predictions", [])):
            sdir = Path(row.get("output_dir") or (bdir / f"sample-{idx:05d}"))
            points_file = sdir / "points.json"
            if not points_file.is_file():
                continue
            payload = json.loads(points_file.read_text(encoding="utf-8"))
            frame_paths = [Path(p) for p in payload.get("frame_paths", ())]
            if not frame_paths or not all(p.is_file() for p in frame_paths):
                continue
            name = f"{idx:03d}_{_slug(str(row.get('video', f'sample_{idx}')))}_{_slug(str(row.get('prompt', 'obj')), 24)}.mp4"
            out_mp4 = out_root / bdir.name / name
            render_countfast_video(
                frame_paths,
                payload,
                out_mp4,
                prompt=str(row.get("prompt", "")),
                gt=row.get("ground_truth"),
                fps=args.fps,
                trail=args.trail,
                show_rejected=args.show_rejected,
            )
            rendered += 1
            print(f"Rendered: {out_mp4}", flush=True)
    print(f"Done. Rendered {rendered} video(s) into {out_root}", flush=True)


if __name__ == "__main__":
    main()
