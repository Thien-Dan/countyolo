"""Run the three video methods on the same sampled frames."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from functools import partial
import gc
import multiprocessing
from pathlib import Path
import tempfile

from app.video_ui import (
    METHODS,
    RunCancelledError,
    check_cancelled,
    load_countyolo,
    load_detector,
    prepare_video,
    run_video_frames,
)


# Put CountFast first and start the typically slower OV-DQUO + SAM branch on a second GPU.
BRANCH_ORDER = (2, 1, 0)


def run_branch(index, frames, text, fps, stride, device, offload_state_to_cpu,
               *, verify_presence=False, cancel_event=None):
    import torch

    device = torch.device(device)
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with context:
        try:
            return run_video_frames(
                METHODS[index], frames, text, fps, stride,
                partial(load_countyolo, device=device), partial(load_detector, device), device,
                offload_state_to_cpu=offload_state_to_cpu, profile_gpu=True,
                verify_presence=verify_presence, cancel_event=cancel_event,
            )
        except RunCancelledError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            return f"**{METHODS[index]} failed.**\n\n{exc}", None, None, None
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def compare_video(video, frame_dir, text, fps, max_frames, devices, offload_state_to_cpu,
                  *, verify_presence=False, cancel_event=None):
    """Yield each completed branch, keeping output positions fixed across GPU layouts."""
    with ExitStack() as resources:
        folder = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix="counting_compare_")))
        frames, stride = prepare_video(video, frame_dir, text, fps, max_frames, save_to=folder,
                                       cancel_event=cancel_event)
        if len(frames) < 3:
            raise ValueError("Comparing all three methods requires at least 3 sampled frames.")

        check_cancelled(cancel_event)
        results = [("Waiting for result…", None, None, None) for _ in METHODS]
        yield tuple(item for result in results for item in result)
        extra_kwargs = {}
        if verify_presence:
            extra_kwargs["verify_presence"] = True
        if len(devices) == 1:
            if cancel_event is not None:
                extra_kwargs["cancel_event"] = cancel_event
            for index in BRANCH_ORDER:
                check_cancelled(cancel_event)
                results[index] = run_branch(
                    index, frames=frames, text=text, fps=fps, stride=stride,
                    device=devices[0], offload_state_to_cpu=offload_state_to_cpu, **extra_kwargs,
                )
                yield tuple(item for result in results for item in result)
            return

        # Spawn one isolated process per GPU so CUDA and model caches stay local to each worker.
        context = multiprocessing.get_context("spawn")
        workers = [resources.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=context))
                   for _ in devices]
        pending = {}
        for position, index in enumerate(BRANCH_ORDER):
            slot = position % len(devices)
            pending[workers[slot].submit(
                run_branch, index, frames=frames, text=text, fps=fps, stride=stride,
                device=devices[slot], offload_state_to_cpu=offload_state_to_cpu, **extra_kwargs,
            )] = index
        for future in as_completed(pending):
            if cancel_event is not None and cancel_event.is_set():
                for fut in pending:
                    fut.cancel()
                raise RunCancelledError("Đã dừng bởi người dùng.")
            index = pending[future]
            try:
                results[index] = future.result()
            except Exception as exc:
                results[index] = (f"**{METHODS[index]} failed.**\n\n{exc}", None, None, None)
            yield tuple(item for result in results for item in result)
