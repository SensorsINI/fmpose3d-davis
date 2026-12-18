#!/usr/bin/env python3
"""Show DAVIS APS frames from jAER with an FMPose3D skeleton on each one.

A second window draws the same pose in 3D. It uses ``poses_3d_world``, the
17 root-relative joints after the demo's camera-to-world rotation, so Z is up.

The frame stays at the camera size. YOLO letterboxes it to 416x416. HRNet
warps the detected person to 288x384. The grayscale plane is copied to three
channels because both networks expect color.

From fmpose3d-davis, with ~/.venvs/fmpose3d-davis active:

    python scripts/jaer_fmpose_frames.py
    python scripts/jaer_fmpose_frames.py "/path/to/recording.aedat4"

jAER has to be this tree (ant run / scripts/run-jaer.sh), so sharedmemory aps
is in the process. The window runs for 60 seconds, and it stops early when free
GPU memory is under 512 MB or when this process's allocation grows after the
first frame. A temp file records the last Hugging Face check so a cached lifter
is reused for a week. Each frame prints the GPU time of 2D detection and the
3D lift, and the mean is printed at the end. Ctrl-C closes the plot. jAER exits only when this script started it.
Run one copy. This card also draws the jAER window.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyjaer
from fmpose3d.common.config import FMPose3DConfig
from fmpose3d.inference_api.fmpose3d import FMPose3DInference, ResultStatus
from fmpose3d.utils.weights import HF_REPO_ID

# One Hub check per week when the lifter weights are already cached.
_HF_CHECK_INTERVAL_S = 7 * 24 * 60 * 60
_HF_STAMP = Path(tempfile.gettempdir()) / "fmpose3d-davis-hf-check"

# H36M limb pairs, same order as the FMPose3D demo.
# True marks the left side, drawn blue. The right side is red.
_LIMBS = (
    ((0, 1), False), ((1, 2), False), ((2, 3), False),
    ((0, 4), True), ((4, 5), True), ((5, 6), True),
    ((0, 7), True), ((7, 8), True), ((8, 9), True), ((9, 10), True),
    ((8, 11), True), ((11, 12), True), ((12, 13), True),
    ((8, 14), False), ((14, 15), False), ((15, 16), False),
)


def _hf_stamp_fresh() -> bool:
    try:
        age_s = time.time() - _HF_STAMP.stat().st_mtime
    except OSError:
        return False
    return age_s < _HF_CHECK_INTERVAL_S


def _write_hf_stamp() -> None:
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        _HF_STAMP.write_text(when + "\n")
    except OSError:
        return


def _cached_lifter(filename: str) -> str | None:
    """Local path of a cached Hub file. This does not contact the Hub."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(HF_REPO_ID, filename)
    if isinstance(found, str) and Path(found).is_file():
        return found
    return None


def _load_lifter() -> FMPose3DInference:
    """Open the lifter. Ask the Hub at most once a week when the file is cached."""
    cfg = FMPose3DConfig()
    filename = f"{cfg.model_type.value}.pth"
    if _hf_stamp_fresh():
        cached = _cached_lifter(filename)
        if cached is not None:
            return FMPose3DInference(model_cfg=cfg, model_weights_path=cached)
    api = FMPose3DInference(model_cfg=cfg)
    _write_hf_stamp()
    return api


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
    for (a, b), _left in _LIMBS:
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


class _Skeleton3D:
    """One matplotlib window. Joints are world-frame, with Z up."""

    def __init__(self) -> None:
        self.fig = plt.figure("pose 3D")
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.view_init(elev=15, azim=70)
        self.lines = []
        for _pair, left in _LIMBS:
            color = (0.0, 0.0, 1.0) if left else (1.0, 0.0, 0.0)
            line, = self.ax.plot([0, 0], [0, 0], [0, 0], lw=2, color=color)
            self.lines.append(line)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_zlabel("z")
        self._set_box(np.zeros(3))

    def update(self, joints: np.ndarray | None) -> None:
        if joints is None:
            for line in self.lines:
                line.set_data_3d([], [], [])
            return
        for line, ((a, b), _left) in zip(self.lines, _LIMBS):
            seg = joints[[a, b]]
            line.set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
        self._set_box(joints[0])

    def _set_box(self, root: np.ndarray) -> None:
        radius = 0.72
        self.ax.set_xlim(root[0] - radius, root[0] + radius)
        self.ax.set_ylim(root[1] - radius, root[1] + radius)
        self.ax.set_zlim(root[2] - 0.7, root[2] + 0.7)


# GPU milliseconds per inference stage. Same idea as dextra-roshambo CudaTimer.
_cuda_ms: dict[str, list[float]] = {}


class _CudaTimer:
    """Elapsed GPU time for one stage, in milliseconds."""

    def __init__(self, name: str) -> None:
        import torch

        self.name = name
        self.ms = 0.0
        self._on = torch.cuda.is_available()
        if self._on:
            self._start = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)

    def __enter__(self) -> "_CudaTimer":
        if self._on:
            self._start.record()
        return self

    def __exit__(self, *args: object) -> None:
        if not self._on:
            return
        import torch

        self._end.record()
        torch.cuda.synchronize()
        self.ms = float(self._start.elapsed_time(self._end))
        _cuda_ms.setdefault(self.name, []).append(self.ms)


def _print_frame_time(index: int, times: dict[str, float]) -> None:
    total = sum(times.values())
    parts = ", ".join(f"{name} {ms:.1f}" for name, ms in times.items())
    print(f"frame {index} inference {total:.1f} ms ({parts})", flush=True)


def _print_timing() -> None:
    if not _cuda_ms:
        return
    print("== Timing statistics ==", flush=True)
    for name, values in _cuda_ms.items():
        mean = float(np.mean(values))
        if mean < 1000.0:
            print(f"{name}: {mean:.2f} ms ({len(values)} samples)", flush=True)
        else:
            print(f"{name}: {mean / 1000.0:.2f} s ({len(values)} samples)", flush=True)


def _joints_3d(pose_3d: np.ndarray) -> np.ndarray | None:
    """First frame, or None when the lift did not return 17 finite joints."""
    joints = np.asarray(pose_3d)
    if joints.ndim != 3 or joints.shape[1:] != (17, 3):
        return None
    one = np.asarray(joints[0], dtype=np.float64)
    if not np.isfinite(one).all():
        return None
    return one


def _show_frame(
    api: FMPose3DInference, jaer: pyjaer.JaerRemote
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
    """RGB camera image, joints when a person is found, and GPU milliseconds per stage."""
    bgr = _gray_to_bgr(jaer.aps_frame(timeout=0.05).image)
    times: dict[str, float] = {}
    with _CudaTimer("prepare_2d") as timed:
        pose_2d = api.prepare_2d(bgr)
    times["prepare_2d"] = timed.ms
    status, _message = pose_2d.get_status_info()
    joints = None
    if status not in {ResultStatus.EMPTY, ResultStatus.INVALID}:
        with _CudaTimer("pose_3d") as timed:
            pose_3d = api.pose_3d(pose_2d)
        times["pose_3d"] = timed.ms
        joints = _joints_3d(pose_3d.poses_3d_world)
        bgr = _draw(bgr, pose_2d.keypoints, pose_2d.scores)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), joints, times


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
        api = _load_lifter()
        plt.ion()
        plt.figure("DAVIS")
        image = None
        skeleton = _Skeleton3D()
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
            try:
                frame, joints, times = _show_frame(api, jaer)
            except TimeoutError:
                plt.pause(0.05)
                continue
            plt.figure("DAVIS")
            if image is None:
                image = plt.imshow(frame)
                plt.axis("off")
                plt.title(chip)
            else:
                image.set_data(frame)
            skeleton.update(joints)
            plt.pause(0.001)
            frames += 1
            _print_frame_time(frames, times)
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
        _print_timing()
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
