#!/usr/bin/env python3
"""Show DAVIS gray frames and the event frames between them, with FMPose3D skeletons.

YOLO runs on each gray frame. Event frames reuse that person box and do not
run the detector. HRNet stays feedforward: the previous joints only move the
crop. The 3D lift of each modality warm-starts from that modality's previous
pose. A second window draws the latest pose in 3D from ``poses_3d_world``.

The frame stays at the camera size. YOLO letterboxes it to 416x416. HRNet
warps the person box to 288x384. The grayscale plane is copied to three
channels because both networks expect color. The event-count frame has to be
that same camera size. ``--lift-event-background`` maps empty event pixels
from black to gray 0.5, so the person outline stays brighter than the
background. The default leaves the published event frame unchanged.

From fmpose3d-davis, with ~/.venvs/fmpose3d-davis active:

    python scripts/jaer_fmpose_frames.py
    python scripts/jaer_fmpose_frames.py --skip-gray-frames 3
    python scripts/jaer_fmpose_frames.py --lift-event-background
    python scripts/jaer_fmpose_frames.py "/path/to/recording.aedat4"

``--skip-gray-frames`` is how many gray frames to drop after each gray frame
that is processed. The default 0 processes every gray frame that arrives.
Skipped gray frames are still read, so the next gray frame can arrive, and
event frames between them are still processed. Each cycle copies every unread
gray slot and every unread event-count slot out of the mmap, then runs pose on
those frames in timestamp order. The cycle waits only after that producer
backlog is empty.

jAER has to be this tree (ant run / scripts/run-jaer.sh), so sharedmemory aps
is in the process. The window runs for 60 seconds, and it stops early when free
GPU memory is under 512 MB or when this process's allocation grows after the
first frame. A temp file records the last Hugging Face check so a cached lifter
is reused for a week. During the run each processed gray frame starts a line
``gray NN``, then the event inferences and skipped gray frames that follow it.
Event counts include the mmap ``seq`` range.
The GPU times are printed at the end. Ctrl-C closes the plot. jAER exits
only when this script started it. Run one copy. This card also draws the jAER
window.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pyjaer
from fmpose3d.common.camera import normalize_screen_coordinates
from fmpose3d.common.config import FMPose3DConfig
from fmpose3d.inference_api.fmpose3d import (
    FMPose3DInference,
    Pose2DResult,
    ResultStatus,
    _DEFAULT_CAM_ROTATION,
)
from fmpose3d.lib.preprocess import h36m_coco_format
from fmpose3d.utils.weights import HF_REPO_ID

# One Hub check per week when the lifter weights are already cached.
_HF_CHECK_INTERVAL_S = 7 * 24 * 60 * 60
_HF_STAMP = Path(tempfile.gettempdir()) / "fmpose3d-davis-hf-check"

# Warm-start the lift at this flow time. The sampler still finishes at t = 1.
_LIFT_T0 = 1.0 / 3.0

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
            api = FMPose3DInference(model_cfg=cfg, model_weights_path=cached)
            api.setup_runtime()
            return api
    api = FMPose3DInference(model_cfg=cfg)
    api.setup_runtime()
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


def _lift_event_background(image: np.ndarray) -> np.ndarray:
    """Map event counts into the upper half, with empty pixels at gray 0.5."""
    return (image.astype(np.uint16) // 2 + 128).astype(np.uint8)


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


def _hrnet(api: FMPose3DInference):
    """Loaded YOLO + HRNet wrapper. setup_runtime has already run."""
    return api._estimator_2d._model


def _detect_box(api: FMPose3DInference, bgr: np.ndarray) -> list[float] | None:
    """Highest-scoring YOLO person box, or None. Gray frames only."""
    from fmpose3d.lib.yolov3.human_detector import yolo_human_det

    model = _hrnet(api)
    bboxs, scores = yolo_human_det(
        bgr, model._human_model, reso=model.det_dim, confidence=model.thred_score,
    )
    if bboxs is None or len(bboxs) == 0:
        return None
    best = int(np.argmax(np.asarray(scores).reshape(-1)))
    return [float(v) for v in bboxs[best][:4]]


def _box_from_pose(pose_2d: Pose2DResult, width: int, height: int) -> list[float] | None:
    """Axis-aligned box around confident joints, padded so HRNet still sees the body."""
    pts = pose_2d.keypoints[0, 0]
    conf = pose_2d.scores[0, 0]
    keep = conf >= 0.05
    if int(np.count_nonzero(keep)) < 4:
        return None
    xs = pts[keep, 0]
    ys = pts[keep, 1]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    pad_x = max(8.0, 0.15 * (x2 - x1))
    pad_y = max(8.0, 0.15 * (y2 - y1))
    x1 = max(0.0, x1 - pad_x)
    y1 = max(0.0, y1 - pad_y)
    x2 = min(float(width - 1), x2 + pad_x)
    y2 = min(float(height - 1), y2 + pad_y)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return [x1, y1, x2, y2]


def _empty_pose(height: int, width: int) -> Pose2DResult:
    return Pose2DResult(
        keypoints=np.zeros((1, 1, 17, 2), dtype=np.float32),
        scores=np.zeros((1, 1, 17), dtype=np.float32),
        image_size=(height, width),
        valid_frames_mask=np.array([False]),
    )


def _pose_in_box(api: FMPose3DInference, bgr: np.ndarray, box: list[float] | None) -> Pose2DResult:
    """HRNet on one person box. No detector. Returns H36M joints."""
    import torch
    from fmpose3d.lib.hrnet.lib.utils.inference import get_final_preds
    from fmpose3d.lib.hrnet.lib.utils.utilitys import PreProcess

    height, width = bgr.shape[:2]
    if box is None:
        return _empty_pose(height, width)
    model = _hrnet(api)
    track_bboxs = [[round(v, 2) for v in box]]
    with torch.no_grad():
        inputs, _origin, center, scale = PreProcess(bgr, track_bboxs, model._hrnet_cfg, 1)
        inputs = inputs[:, [2, 1, 0]]
        device = next(model._pose_model.parameters()).device
        output = model._pose_model(inputs.to(device))
        preds, maxvals = get_final_preds(
            model._hrnet_cfg,
            output.clone().cpu().numpy(),
            np.asarray(center),
            np.asarray(scale),
        )
    coco = np.zeros((1, 1, 17, 2), dtype=np.float32)
    coco_scores = np.zeros((1, 1, 17), dtype=np.float32)
    coco[0, 0] = preds[0]
    coco_scores[0, 0] = maxvals[0].squeeze()
    keypoints, scores, _valid = h36m_coco_format(coco, coco_scores)
    if keypoints.size == 0:
        return _empty_pose(height, width)
    mask = api._estimator_2d._compute_valid_frames_mask(keypoints, scores)
    return Pose2DResult(
        keypoints=keypoints,
        scores=scores,
        image_size=(height, width),
        valid_frames_mask=mask,
    )


def _usable(pose_2d: Pose2DResult) -> bool:
    status, _message = pose_2d.get_status_info()
    return status not in {ResultStatus.EMPTY, ResultStatus.INVALID}


def _euler_from(api: FMPose3DInference, cond, y, steps: int, t0: float):
    """Euler steps from ``t0`` to 1. ``t0`` is 0 for a cold start."""
    import torch

    dt = 1.0 / steps
    start = int(round(t0 * steps))
    model = api._model_3d
    for step in range(start, steps):
        t_s = torch.full(
            (cond.size(0), 1, 1, 1), step * dt, device=cond.device, dtype=cond.dtype,
        )
        y = y + dt * model(cond, y, t_s)
    return y


def _lift(
    api: FMPose3DInference,
    pose_2d: Pose2DResult,
    prev_pose: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift one frame. Returns camera pose ``(17, 3)`` and world pose ``(17, 3)``.

    With no previous pose, this is the stock sampler from Gaussian noise.
    With a previous pose, the ODE starts at ``_LIFT_T0`` from a mix of noise
    and that pose, then takes the remaining steps.
    """
    import torch

    height, width = pose_2d.image_size
    normed = normalize_screen_coordinates(pose_2d.keypoints[0], w=width, h=height)
    steps = api.inference_cfg.sample_steps
    t0 = 0.0 if prev_pose is None else _LIFT_T0
    device = api.device
    joints_left = api._joints_left
    joints_right = api._joints_right

    def _start(pose: np.ndarray | None, flip: bool):
        noise = torch.randn(1, 1, 17, 3, device=device)
        if pose is None or t0 <= 0:
            return noise
        carried = torch.from_numpy(np.asarray(pose, dtype=np.float32)).to(device).view(1, 1, 17, 3)
        if flip:
            carried = carried.clone()
            carried[:, :, :, 0] *= -1
            carried[:, :, joints_left + joints_right, :] = carried[:, :, joints_right + joints_left, :]
        return (1.0 - t0) * noise + t0 * carried

    if api.inference_cfg.test_augmentation:
        flipped = np.array(normed, copy=True)
        flipped[:, :, 0] *= -1
        flipped[:, joints_left + joints_right] = flipped[:, joints_right + joints_left]
        cond = torch.from_numpy(normed.astype("float32")).to(device).unsqueeze(0)
        cond_flip = torch.from_numpy(flipped.astype("float32")).to(device).unsqueeze(0)
        out = _euler_from(api, cond, _start(prev_pose, False), steps, t0)
        out_flip = _euler_from(api, cond_flip, _start(prev_pose, True), steps, t0)
        out_flip[:, :, :, 0] *= -1
        out_flip[:, :, joints_left + joints_right, :] = out_flip[:, :, joints_right + joints_left, :]
        raw = ((out + out_flip) / 2)[:, api._pad].unsqueeze(1)
    else:
        cond = torch.from_numpy(normed.astype("float32")).to(device).unsqueeze(0)
        raw = _euler_from(api, cond, _start(prev_pose, False), steps, t0)[:, api._pad].unsqueeze(1)

    pose_3d, pose_world = api._postprocessor(raw, camera_rotation=_DEFAULT_CAM_ROTATION)
    return pose_3d, pose_world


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


class _OrderLine:
    """One console line per processed gray frame, then the events and skips after it."""

    def __init__(self) -> None:
        self._open = False
        self._gray = ""
        self._events = 0
        self._event_seq0 = 0
        self._event_seq1 = 0
        self._skips = 0

    def gray(self, index: int) -> None:
        self.close()
        self._gray = f"gray {index}"
        self._events = 0
        self._event_seq0 = 0
        self._event_seq1 = 0
        self._skips = 0
        self._open = True
        self._write()

    def event(self, seq: int) -> None:
        if not self._open:
            self._gray = ""
            self._open = True
        self._events += 1
        if self._event_seq0 == 0:
            self._event_seq0 = seq
        self._event_seq1 = seq
        self._write()

    def skip(self) -> None:
        if not self._open:
            self._gray = ""
            self._open = True
        self._skips += 1
        self._write()

    def close(self) -> None:
        if self._open:
            print(flush=True)
            self._open = False

    def _write(self) -> None:
        parts: list[str] = []
        if self._gray:
            parts.append(self._gray)
        if self._events:
            if self._event_seq0 == self._event_seq1:
                parts.append(f"event(x{self._events} seq {self._event_seq0})")
            else:
                parts.append(
                    f"event(x{self._events} seq {self._event_seq0}-{self._event_seq1})"
                )
        if self._skips:
            parts.append(f"skip(x{self._skips})")
        print("\r" + ", ".join(parts), end="", flush=True)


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
    if joints.ndim == 3 and joints.shape[0] == 1:
        joints = joints[0]
    if joints.shape != (17, 3):
        return None
    one = np.asarray(joints, dtype=np.float64)
    if not np.isfinite(one).all():
        return None
    return one


class _Track:
    """Last box and last camera-frame pose for one modality."""

    def __init__(self) -> None:
        self.box: list[float] | None = None
        self.pose_3d: np.ndarray | None = None


def _infer(
    api: FMPose3DInference,
    bgr: np.ndarray,
    box: list[float] | None,
    track: _Track,
    *,
    detect: bool,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], list[float] | None]:
    """RGB image, world joints, GPU times, and the box used for this frame."""
    times: dict[str, float] = {}
    height, width = bgr.shape[:2]
    with _CudaTimer("prepare_2d") as timed:
        if detect:
            found = _detect_box(api, bgr)
            if found is None:
                found = track.box
            box = found
        pose_2d = _pose_in_box(api, bgr, box)
    times["prepare_2d"] = timed.ms
    joints = None
    if _usable(pose_2d):
        with _CudaTimer("pose_3d") as timed:
            pose_cam, pose_world = _lift(api, pose_2d, track.pose_3d)
        times["pose_3d"] = timed.ms
        joints = _joints_3d(pose_world)
        if joints is not None:
            track.pose_3d = np.asarray(pose_cam, dtype=np.float32)
        drawn = _box_from_pose(pose_2d, width, height)
        if drawn is not None:
            track.box = drawn
        elif box is not None:
            track.box = box
        bgr = _draw(bgr, pose_2d.keypoints, pose_2d.scores)
    elif box is not None:
        track.box = box
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), joints, times, box


def _pump_mouse(*figures) -> None:
    """Process mouse and window events. Does not redraw or raise a window."""
    for fig in figures:
        if fig is not None and plt.fignum_exists(fig.number):
            fig.canvas.flush_events()


def _draw_figure(fig) -> None:
    """Paint one figure that just received new data.

    ``draw`` renders and blits on this thread, so the window shows the frame
    that was just processed. The idle path still uses ``flush_events`` alone.
    """
    if fig is None or not plt.fignum_exists(fig.number):
        return
    fig.canvas.draw()
    fig.canvas.flush_events()


def _show(ax, image_artist, frame: np.ndarray, title: str):
    if image_artist is None:
        image_artist = ax.imshow(frame)
        ax.set_axis_off()
        ax.set_title(title)
    else:
        image_artist.set_data(frame)
    return image_artist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", help="AEDAT-4 to open and play. Omit if jAER is already playing.")
    parser.add_argument("--seconds", type=float, default=60, help="Stop after this many seconds. 0 runs until Ctrl-C.")
    parser.add_argument(
        "--skip-gray-frames",
        type=int,
        default=0,
        help="Gray frames to skip after each processed gray frame. 0 processes every gray frame.",
    )
    parser.add_argument(
        "--lift-event-background",
        action="store_true",
        help="Lift empty event pixels from black to gray 0.5 before pose. Default leaves the event frame unchanged.",
    )
    parser.add_argument(
        "--min-free-mb",
        type=float,
        default=512,
        help="Stop before the next frame when the GPU has less than this much free.",
    )
    args = parser.parse_args()
    if args.skip_gray_frames < 0:
        raise SystemExit("--skip-gray-frames must be 0 or more.")

    jaer = None
    baseline_alloc: float | None = None
    frames = 0
    gray_done = 0
    gray_skipped = 0
    event_done = 0
    order = _OrderLine()
    try:
        jaer = _connect()
        if args.recording:
            path = str(Path(args.recording).expanduser().resolve())
            jaer.viewer.open_file(path)
            jaer.viewer.play()
        chip = _wait_for_davis()
        api = _load_lifter()
        plt.ion()
        gray_fig = plt.figure("DAVIS")
        gray_ax = gray_fig.add_subplot(111)
        event_fig = plt.figure("DAVIS events")
        event_ax = event_fig.add_subplot(111)
        gray_image = None
        event_image = None
        skeleton = _Skeleton3D()
        gray_track = _Track()
        event_track = _Track()
        gray_box: list[float] | None = None
        camera_shape: tuple[int, int] | None = None
        pending_grays: deque = deque()
        pending_events: deque = deque()
        gray_seen = 0
        last_event_seq = 0
        started = time.monotonic()

        def _drain_producer() -> None:
            """Copy every unread mmap slot into the local queues."""
            nonlocal last_event_seq
            while True:
                try:
                    pending_grays.append(jaer.aps_frame(timeout=0.0, first="oldest"))
                except TimeoutError:
                    break
            while True:
                try:
                    event = jaer.event_frame(timeout=0.0, first="oldest")
                except TimeoutError:
                    break
                if last_event_seq and event.seq > last_event_seq + 1:
                    order.close()
                    print(
                        f"event seq gap {last_event_seq} -> {event.seq}",
                        flush=True,
                    )
                last_event_seq = event.seq
                pending_events.append(event)

        while True:
            # Copy the producer backlog out of the mmap before any GPU work.
            # APS is double-buffered and event-count frames use a 32-slot ring.
            _drain_producer()
            if not pending_grays and not pending_events:
                if args.seconds > 0 and time.monotonic() - started >= args.seconds:
                    order.close()
                    print(f"stopped after {args.seconds:.0f} s", flush=True)
                    break
                stats = _gpu_mb()
                if stats is not None and baseline_alloc is not None:
                    free_mb, alloc_mb, _reserved_mb = stats
                    if free_mb < args.min_free_mb:
                        order.close()
                        print(
                            f"stopped: {free_mb:.0f} MB free on the GPU, under {args.min_free_mb:.0f} MB",
                            flush=True,
                        )
                        break
                    if alloc_mb > baseline_alloc + 128:
                        order.close()
                        print(
                            f"stopped: this process grew from {baseline_alloc:.0f} MB to {alloc_mb:.0f} MB on the GPU",
                            flush=True,
                        )
                        break
                # Paused or waiting: leave the plots alone and only service the mouse.
                _pump_mouse(gray_fig, event_fig, skeleton.fig)
                time.sleep(0.02)
                continue
            take_event = bool(pending_events) and (
                not pending_grays
                or pending_events[0].timestamp_end_us <= pending_grays[0].timestamp_us
            )
            if not take_event:
                gray = pending_grays.popleft()
                camera_shape = gray.image.shape
                gray_seen += 1
                if (gray_seen - 1) % (args.skip_gray_frames + 1) != 0:
                    gray_skipped += 1
                    order.skip()
                    _pump_mouse(gray_fig, event_fig, skeleton.fig)
                    continue
                bgr = _gray_to_bgr(gray.image)
                frame, joints, times, gray_box = _infer(
                    api, bgr, gray_track.box, gray_track, detect=True,
                )
                if gray_box is not None:
                    event_track.box = list(gray_box)
                gray_image = _show(gray_ax, gray_image, frame, chip)
                skeleton.update(joints)
                _draw_figure(gray_fig)
                _draw_figure(skeleton.fig)
                frames += 1
                gray_done += 1
                order.gray(frames)
            else:
                events = pending_events.popleft()
                if camera_shape is not None and events.image.shape != camera_shape:
                    raise SystemExit(
                        "Event-count frame is "
                        f"{events.image.shape[1]}x{events.image.shape[0]}, "
                        f"and the gray frame is {camera_shape[1]}x{camera_shape[0]}. "
                        "Set the DNN output image to the full chip size."
                    )
                event_image_u8 = events.image
                if args.lift_event_background:
                    event_image_u8 = _lift_event_background(event_image_u8)
                bgr = _gray_to_bgr(event_image_u8)
                box = event_track.box if event_track.box is not None else gray_box
                if box is None and gray_done:
                    height, width = bgr.shape[:2]
                    box = [0.0, 0.0, float(width - 1), float(height - 1)]
                if box is None:
                    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    joints = None
                    times = {}
                else:
                    frame, joints, times, _used = _infer(
                        api, bgr, box, event_track, detect=False,
                    )
                event_image = _show(event_ax, event_image, frame, "event counts")
                if joints is not None:
                    skeleton.update(joints)
                    _draw_figure(skeleton.fig)
                _draw_figure(event_fig)
                frames += 1
                event_done += 1
                order.event(events.seq)
            stats = _gpu_mb()
            if stats is not None and baseline_alloc is None and frames:
                _free_mb, alloc_mb, _reserved_mb = stats
                baseline_alloc = alloc_mb
    except KeyboardInterrupt:
        pass
    finally:
        order.close()
        _print_timing()
        print(
            f"gray processed {gray_done}, gray skipped {gray_skipped}, event processed {event_done}",
            flush=True,
        )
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
