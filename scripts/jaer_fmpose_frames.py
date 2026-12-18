#!/usr/bin/env python3
"""Show DAVIS APS frames from jAER with an FMPose3D skeleton on each one.

The frame stays at the camera size. YOLO letterboxes it to 416x416. HRNet
warps the detected person to 288x384. The grayscale plane is copied to three
channels because both networks expect color.

From fmpose3d-davis, with ~/.venvs/fmpose3d-davis active:

    python scripts/jaer_fmpose_frames.py
    python scripts/jaer_fmpose_frames.py "/path/to/recording.aedat4"

jAER has to be this tree (ant run / scripts/run-jaer.sh), so sharedmemory aps
is in the process. The window runs for 60 seconds, and it stops early when free
GPU memory is under 512 MB or when this process's allocation grows after the
first frame. Ctrl-C closes the plot. jAER exits only when this script started it.
Run one copy. This card also draws the jAER window.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyjaer
from fmpose3d.inference_api.fmpose3d import FMPose3DInference, ResultStatus

# H36M limb pairs, same order as the FMPose3D demo.
_LIMBS = (
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12),
    (12, 13), (8, 14), (14, 15), (15, 16),
)


def _connect() -> pyjaer.JaerRemote:
    try:
        return pyjaer.attach()  # window already playing
    except pyjaer.JaerTimeout:
        return pyjaer.launch()  # nothing answering; start the installed jAER


def _wait_for_davis(timeout: float = 20.0) -> str:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        found = pyjaer.discover(timeout=0.6)
        for proc in found:
            name = proc.chip_class or ""
            if "davis" in name.lower():
                return name
            last = name or last
        time.sleep(0.4)
    shown = last or "no chip"
    raise SystemExit(f"Need a DAVIS camera or a DAVIS recording. Discovery reported {shown}.")


def _gray_to_bgr(image: np.ndarray) -> np.ndarray:
    """Upright BGR at the camera size. jAER stores y=0 on the bottom row."""
    upright = np.flipud(image)
    return cv2.cvtColor(upright, cv2.COLOR_GRAY2BGR)


def _draw(bgr: np.ndarray, keypoints: np.ndarray, scores: np.ndarray) -> np.ndarray:
    canvas = bgr.copy()
    pts = keypoints[0, 0]
    conf = scores[0, 0]
    for a, b in _LIMBS:
        if conf[a] < 0.05 or conf[b] < 0.05:
            continue
        p1 = tuple(np.round(pts[a]).astype(int))
        p2 = tuple(np.round(pts[b]).astype(int))
        cv2.line(canvas, p1, p2, (0, 220, 0), 1, cv2.LINE_AA)
    for p, c in zip(pts, conf):
        if c < 0.05:
            continue
        cv2.circle(canvas, tuple(np.round(p).astype(int)), 2, (0, 80, 255), -1, cv2.LINE_AA)
    return canvas


def _gpu_mb() -> tuple[float, float, float] | None:
    """Free MB on the card, MB this process has allocated, and MB it has reserved.

    Free memory comes from the driver, so it includes the desktop and jAER.
    Allocation is tensors still held. Reserved is PyTorch's cache, which stays
    after the first frames and is not a leak by itself. Returns None when CUDA is off.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    free, _total = torch.cuda.mem_get_info()
    return free / 2**20, torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20


def _print_gpu_end(baseline_alloc: float | None, frames: int) -> None:
    """Print memory before the cache is released, so growth from the first frame is visible."""
    stats = _gpu_mb()
    if stats is None:
        print(f"{frames} frames, CUDA off", flush=True)
        return
    free_mb, alloc_mb, reserved_mb = stats
    if baseline_alloc is None:
        print(
            f"{frames} frames, GPU {alloc_mb:.0f} MB allocated, "
            f"{reserved_mb:.0f} MB reserved, {free_mb:.0f} MB free",
            flush=True,
        )
        return
    delta = alloc_mb - baseline_alloc
    print(
        f"{frames} frames, GPU {alloc_mb:.0f} MB allocated ({delta:+.0f} from {baseline_alloc:.0f}), "
        f"{reserved_mb:.0f} MB reserved, {free_mb:.0f} MB free",
        flush=True,
    )


def _release_gpu() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _show_frame(api: FMPose3DInference, jaer: pyjaer.JaerRemote) -> np.ndarray:
    """RGB image for imshow: the APS frame, with a skeleton when a person is found."""
    bgr = _gray_to_bgr(jaer.aps_frame().image)
    pose_2d = api.prepare_2d(bgr)
    status, _message = pose_2d.get_status_info()
    if status not in {ResultStatus.EMPTY, ResultStatus.INVALID}:
        api.pose_3d(pose_2d)
        bgr = _draw(bgr, pose_2d.keypoints, pose_2d.scores)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", help="AEDAT-4 to open and play. Omit if jAER is already playing.")
    parser.add_argument("--seconds", type=float, default=60, help="Stop after this many seconds. 0 runs until Ctrl-C.")
    parser.add_argument(
        "--min-free-mb",
        type=float,
        default=512,
        help="Stop before the next frame when the GPU has less than this much free.",
    )
    args = parser.parse_args()

    jaer = None
    baseline_alloc: float | None = None
    frames = 0
    try:
        jaer = _connect()
        if args.recording:
            path = str(Path(args.recording).expanduser().resolve())
            jaer.viewer.open_file(path)
            jaer.viewer.play()
        chip = _wait_for_davis()
        api = FMPose3DInference()
        plt.ion()
        image = None
        started = time.monotonic()
        while True:
            if args.seconds > 0 and time.monotonic() - started >= args.seconds:
                print(f"stopped after {args.seconds:.0f} s", flush=True)
                break
            stats = _gpu_mb()
            if stats is not None and baseline_alloc is not None:
                free_mb, alloc_mb, _reserved_mb = stats
                if free_mb < args.min_free_mb:
                    print(
                        f"stopped: {free_mb:.0f} MB free on the GPU, under {args.min_free_mb:.0f} MB",
                        flush=True,
                    )
                    break
                if alloc_mb > baseline_alloc + 128:
                    print(
                        f"stopped: this process grew from {baseline_alloc:.0f} MB to {alloc_mb:.0f} MB on the GPU",
                        flush=True,
                    )
                    break
            frame = _show_frame(api, jaer)
            if image is None:
                image = plt.imshow(frame)
                plt.axis("off")
                plt.title(chip)
            else:
                image.set_data(frame)
            plt.pause(0.001)
            frames += 1
            stats = _gpu_mb()
            if stats is not None:
                free_mb, alloc_mb, _reserved_mb = stats
                if baseline_alloc is None:
                    baseline_alloc = alloc_mb
                    print(
                        f"GPU {alloc_mb:.0f} MB allocated, {free_mb:.0f} MB free",
                        flush=True,
                    )
    except KeyboardInterrupt:
        pass
    finally:
        _print_gpu_end(baseline_alloc, frames)
        plt.close("all")
        _release_gpu()
        if jaer is not None and jaer.started_here:
            jaer.quit()


if __name__ == "__main__":
    try:
        main()
    except pyjaer.CommandError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
