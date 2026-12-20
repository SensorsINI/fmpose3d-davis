# fmpose3d-davis

Application that reads DAVIS frames and events from jAER and runs FMPose3D. It sits beside `jaer` and `FMPose3D` in this Dropbox folder so it syncs across machines.

- **jAER / pyjaer** is the camera and playback server.
- **FMPose3D** is the model library. Graft code stays there.
- **This repo** is the DAVIS loop: read frames and events, run pose, ask for the next snapshot.

The Python environment is local to each machine and is not in this folder. `uv sync` installs this project’s dependencies, including the editable checkouts of `FMPose3D` and `jaer/pyjaer`. `jaer/.venv` stays the pyjaer-only environment. Do not create a `.venv` in this folder; Dropbox would sync it. Point uv at the local env:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/fmpose3d-davis"
```

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\fmpose3d-davis"
```

Then sync one CUDA extra. This PC (RTX 2080 SUPER):

```powershell
uv sync --extra cu128
```

The lab GTX 980 Ti:

```bash
uv sync --extra cu126
```

A sync with neither extra takes torch from PyPI, which is CPU-only on Windows.

Playback check, with jAER started from the jAER tree (`scripts/run-jaer.sh`):

```bash
source ~/.venvs/fmpose3d-davis/bin/activate
python scripts/jaer_fmpose_frames.py "/path/to/recording.aedat4"
```

The script sends each APS frame at the camera size, runs YOLO and HRNet on that gray frame, and draws the skeleton. `--skip-gray-frames N` drops N gray frames after each processed gray frame; the default 0 keeps every gray frame. Between gray frames it runs HRNet on each event-count frame, using the person box from the last gray detection and no YOLO. Each cycle copies every unread gray slot and every unread event-count slot out of the mmap, then runs pose on those frames in timestamp order. The cycle waits only after that producer backlog is empty. The event frame has to be the camera size. `--lift-event-background` lifts empty event pixels from black to gray 0.5 before HRNet; the default leaves the published event frame unchanged. A second window shows the event frame and its skeleton, and a third window draws the latest 17 joints in 3D. During the run each processed gray frame starts a line `gray NN`, followed by the event inferences and skipped gray frames after it. Event counts include the mmap sequence range. GPU times are printed at the end. It stops after 60 seconds, or sooner when free GPU memory is under 512 MB. Ctrl-C stops it too. Run one copy.
