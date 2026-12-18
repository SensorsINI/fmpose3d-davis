# fmpose3d-davis

Application that reads DAVIS frames and events from jAER and runs FMPose3D. It sits beside `jaer` and `FMPose3D` in this Dropbox folder so it syncs across machines.

- **jAER / pyjaer** is the camera and playback server.
- **FMPose3D** is the model library. Graft code stays there.
- **This repo** is the DAVIS loop: read frames and events, run pose, ask for the next snapshot.

The Python environment is local to each machine and is not in this folder. Create it at `~/.venvs/fmpose3d-davis` (Python 3.12, uv) and install this app’s two libraries there, both editable: `FMPose3D` and `jaer/pyjaer`. `jaer/.venv` stays the pyjaer-only environment. Do not create a `.venv` in this folder; Dropbox would sync it.

Playback check, with jAER started from the jAER tree (`scripts/run-jaer.sh`):

```bash
source ~/.venvs/fmpose3d-davis/bin/activate
python scripts/jaer_fmpose_frames.py "/path/to/recording.aedat4"
```

The script sends each APS frame at the camera size and draws the skeleton in a matplotlib window, plus the same 17 joints in a second 3D window. It stops after 60 seconds, or sooner when free GPU memory is under 512 MB. Ctrl-C stops it too. Run one copy.
