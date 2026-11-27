# 🍌 Banana AutoPilot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZFTTO/Banana_AutoPilot/blob/main/notebooks/behavior_cloning_tutorial.ipynb)

Banana AutoPilot is an educational ESP32-S3 driving project. It provides one
readable workflow for manual driving, dataset collection, replay, behavior
cloning, model evaluation, and Manual/Auto driving.

The hardware-facing programs run on a local computer. Behavior cloning can be
learned step by step in the tutorial notebook or run from the command line on a
local computer. The same notebook also supports Google Colab.

> **Non-commercial use only.** Commercial use requires prior written
> permission. See [LICENSE](LICENSE).

## Start here

| Goal | Starting point |
| --- | --- |
| Set up a local computer | Run `uv sync`, then select the project `.venv` in VS Code |
| Collect driving data | `uv run python -m workflows.recording --controller keyboard` |
| Replay a session | `uv run python -m workflows.replay --session datasets/session_001` |
| Learn and train in Colab | Click the **Open in Colab** badge above |
| Train from the command line | `uv run python -m bc.training --dataset-directory datasets --output-directory models/banana_bc_v1` |
| Drive manually or automatically | `uv run python -m workflows.autonomous_driving --model models/banana_bc_v1` |

## End-to-end workflow

```text
ESP32 vehicle
    │
    ├── MJPEG camera stream
    └── WebSocket vehicle control
              │
              ▼
       Collect driving data
              │
              ▼
       Replay and inspect
              │
              ▼
   Train locally or in Colab
              │
              ▼
 model.pt + metadata.json + metrics.json
              │
              ▼
      Manual / Auto driving
```

## What is implemented

| Component | Status |
| --- | --- |
| ESP32 camera stream | Implemented with reconnection |
| Keyboard / Switch controller | Implemented |
| WebSocket vehicle commands | Implemented |
| Dataset recording | Implemented |
| Dataset replay | Implemented; no vehicle connection required |
| Shared Collect / Replay / Drive GUI | Implemented |
| Behavior-cloning tutorial | Implemented for local Jupyter and Colab |
| Local training and evaluation | Implemented |
| Portable model artifact | Implemented |
| Manual / Auto driving | Implemented |

The ESP32 firmware is a separate project and is not included in this
repository.

## Project structure

```text
Banana_AutoPilot/
├── configs/
│   └── settings.py                 # User-editable settings
├── core/
│   ├── camera.py                   # Receive and decode camera frames
│   ├── command.py                  # Shared throttle/steering command
│   ├── controller.py               # Keyboard or Switch input
│   ├── dataset.py                  # Write and load recorded sessions
│   ├── display.py                  # Shared Integrated HUD
│   └── vehicle.py                  # WebSocket vehicle client
├── bc/
│   ├── data.py                     # Sessions, split, and preprocessing
│   ├── model.py                    # Behavior-cloning CNN
│   ├── training.py                 # Production training workflow
│   ├── evaluation.py               # Independent-test metrics and plots
│   ├── artifact.py                 # Save and load model artifacts
│   └── predictor.py                # Camera frame → DriveCommand
├── workflows/
│   ├── recording.py                # Manual driving and data collection
│   ├── replay.py                   # Local dataset playback
│   └── autonomous_driving.py       # Manual / Auto driving
├── notebooks/
│   ├── behavior_cloning_tutorial.ipynb
│   └── colab_environment_test.ipynb
├── datasets/                       # Recorded sessions
├── models/                         # Generated model artifacts
├── tests/
├── pyproject.toml
└── LICENSE
```

The responsibilities are intentionally narrow:

- `configs/` contains values a user may change.
- `core/` contains reusable hardware, data, and GUI components.
- `workflows/` coordinates those components into runnable applications.
- `bc/` contains the production behavior-cloning pipeline.
- `notebooks/` expands that pipeline step by step for teaching and verifies
  compatibility with `bc/`.

## Requirements and setup

- Python 3.12.x
- [uv](https://docs.astral.sh/uv/)
- A compatible ESP32-S3 vehicle for recording and live driving

Python 3.12.x applies to the local command-line applications. The tutorial also
supports the current Google Colab Python runtime by using Colab's preinstalled
scientific packages and importing the cloned project directly.

The locked desktop environment supports macOS on Apple Silicon or Intel,
Windows x64, and Linux on x64 or ARM64. Windows on ARM is not included because
PyTorch does not publish a matching wheel for this dependency set.

Clone the project and install its environment:

```bash
git clone https://github.com/ZFTTO/Banana_AutoPilot.git
cd Banana_AutoPilot
uv sync
```

In VS Code, select the project interpreter:

- macOS / Linux: `.venv/bin/python`
- Windows: `.venv\Scripts\python.exe`

Do not copy `.venv` between computers. Run `uv sync` on each macOS, Windows,
or Linux computer so uv selects the correct platform wheels from the shared
lock file. OpenCV is pinned to `4.11.0.86` because newer macOS wheels can load a
second SDL2 beside Pygame. PyTorch and NumPy are also pinned to versions that
publish compatible Python 3.12 wheels across the supported platforms.

## Configuration

All application settings live in `configs/settings.py`.

Default ESP32 endpoints:

| Setting | Default |
| --- | --- |
| Host | `192.168.4.1` |
| Camera | `http://192.168.4.1:81/stream` |
| Vehicle control | `ws://192.168.4.1:80/ws` |

The configuration is grouped by responsibility:

| Configuration | Purpose |
| --- | --- |
| `Esp32Config` | Host, ports, and endpoint paths |
| `ControllerConfig` | Keyboard or Switch selection |
| `RuntimeConfig` | Shared camera, WebSocket, reconnect, and timeout values |
| `RecordingConfig` | Dataset location and frame matching |
| `InferenceConfig` | Model directory and PyTorch device |
| `DisplayConfig` | Shared GUI dimensions |

Choose the controller with:

```python
mode: Literal["keyboard", "switch"] = "keyboard"
```

Inference defaults to `device="auto"`, which selects CUDA, Apple MPS, or CPU
according to availability.

## Collect data

1. Connect the computer to a network that can reach the ESP32.
2. Confirm the endpoints and controller in `configs/settings.py`.
3. Run:

   ```bash
   uv run python -m workflows.recording
   ```

   The default controller comes from `ControllerConfig.mode`. Override it for
   one run without editing `settings.py`:

   ```bash
   uv run python -m workflows.recording --controller switch
   ```

   Available values are `keyboard` and `switch`.

Keep the Pygame window focused when using the keyboard.

| Key | Action |
| --- | --- |
| W / S | Positive / negative throttle |
| A / D | Left / right steering |
| R | Start or stop recording |
| Q | Exit |

Vehicle commands continue while recording is off. Recording only decides
whether the current image and command are written to the dataset.

The recorder uses the newest camera frame and only saves it when it arrived
after the current command was sampled and is not older than
`RecordingConfig.maximum_frame_age`. This reduces old-image/new-command label
mismatches.

During shutdown, the workflow attempts to confirm a zero-throttle,
zero-steering command before closing the connection. The firmware should also
implement its own command timeout because a disconnected computer cannot send a
stop command.

Camera status in the GUI:

| Status | Meaning |
| --- | --- |
| `LIVE` | A recent frame is available |
| `WAITING` | Connected, but no frame has arrived |
| `STALE` | The displayed frame is too old |
| `OFFLINE` | The camera is disconnected and reconnecting |

## Replay a session

Replay is completely local and never sends a vehicle command.

```bash
uv run python -m workflows.replay --session datasets/session_001
```

Optional playback speed:

```bash
uv run python -m workflows.replay \
  --session datasets/session_001 \
  --speed 0.5
```

| Key | Action |
| --- | --- |
| Space | Play / pause; restart at the end |
| Left / Right | Step backward / forward |
| Up / Down | Change speed from 0.125× to 8× |
| Home | Rewind |
| Q / Esc | Exit |

Replay validates the CSV columns, numeric values, timestamp order, image paths,
and missing files before playback.

Replay accepts only window-close and keyboard events. Joystick and Bluetooth
controller events are blocked because Pygame 2.6.1 can fail while converting a
registered controller event on some macOS and Windows systems. This filtering
does not affect Switch polling in the recording workflow.

## Shared GUI

Collect, Replay, and Drive use the same `814×622` Integrated HUD:

- `720×540` interpolated 4:3 camera image
- `94px` throttle rail on the right
- one translucent steering indicator at the bottom of the image
- `82px` information footer

Display interpolation does not change the JPEG images stored in the dataset.

## Dataset format

```text
datasets/session_001/
├── images/
│   ├── 000001.jpg
│   └── ...
├── labels.csv
└── metadata.json
```

Example `labels.csv`:

```csv
frame,image,timestamp,throttle,steering
1,000001.jpg,251201.508190,-0.19677734375,0.09942626953125
```

- `image` is relative to the session's `images/` directory.
- `timestamp` is the computer's monotonic frame-receive time.
- `throttle` and `steering` are requested commands, not measured telemetry.
- `metadata.json` is written when recording stops.
- A CSV row is only added after its image is written successfully.
- If writing the label fails, the corresponding image is removed.

Newly recorded `session_*` directories are ignored by Git so personal driving
data is not uploaded accidentally.

## Behavior-cloning tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZFTTO/Banana_AutoPilot/blob/main/notebooks/behavior_cloning_tutorial.ipynb)

Open `notebooks/behavior_cloning_tutorial.ipynb` in VS Code/Jupyter or Google
Colab. The same notebook detects its environment automatically.

It teaches the complete pipeline:

1. Select the local or Colab environment.
2. Load and validate recorded sessions.
3. Inspect command distributions and sample images.
4. Split complete sessions into training and validation sets when possible.
5. Implement image preprocessing and a PyTorch Dataset.
6. Verify preprocessing against `bc.data`.
7. Build the CNN and verify its parameter shapes against `bc.model`.
8. Train and restore the best validation checkpoint.
9. Calculate MAE/RMSE and create plots.
10. Export and reload a production-compatible artifact.

For Colab, first create the dataset archive on the recording computer:

```bash
uv run python -m zipfile -c datasets.zip datasets
```

Upload only that archive to Google Drive:

```text
MyDrive/
└── Banana_AutoPilot_Data/
    └── datasets.zip
```

The notebook automatically clones the current project from GitHub into
`/content/Banana_AutoPilot`, adds its modules to the Python import path, and
uses Colab's preinstalled scientific packages. It extracts the archive to
Colab's local `/content` storage for faster image loading. The trained artifact
and its ZIP are saved permanently under:

```text
MyDrive/Banana_AutoPilot_Data/
├── banana_bc_v1.zip
└── models/
    └── banana_bc_v1/
        ├── model.pt
        ├── metadata.json
        ├── metrics.json
        └── plots/
```

On a local computer, the notebook uses the repository directly and reads its
`datasets/` directory. Colab's `/content` directory is temporary; Drive stores
the data and model that must survive after the runtime stops.

## Train locally

The command-line workflow uses the same data, preprocessing, model, and
artifact format:

```bash
uv run python -m bc.training \
  --dataset-directory datasets \
  --output-directory models/banana_bc_v1 \
  --epochs 30
```

Training checks command variation, uses a session-level validation split when
possible, records MAE for throttle and steering, and restores the epoch with the
lowest validation loss.

## Model artifact

Training creates one portable directory:

```text
models/banana_bc_v1/
├── model.pt            # PyTorch state_dict
├── metadata.json       # Architecture, preprocessing, outputs, training config
├── metrics.json        # Loss, MAE, command statistics, and history
└── plots/              # Added by independent evaluation
```

Keep these files together. Inference reads preprocessing and output order from
`metadata.json`; it does not rely on hidden Notebook state.

Generated weights and metrics are ignored by Git.

## Evaluate on independent test sessions

Final MAE/RMSE should be calculated on sessions that were not used for training
or validation. Put those sessions in a separate directory, for example:

```text
datasets/test/
└── session_101/
```

Then run:

```bash
uv run python -m bc.evaluation \
  --model models/banana_bc_v1 \
  --test-dataset datasets/test
```

This writes throttle/steering comparison plots and an error-distribution plot
inside the artifact. Reusing training sessions here would produce overly
optimistic metrics.

## Manual / Auto driving

After training, or after copying a Colab artifact into
`models/banana_bc_v1/`, run:

```bash
uv run python -m workflows.autonomous_driving \
  --model models/banana_bc_v1
```

The workflow starts in `MANUAL` mode.

| Control | Action |
| --- | --- |
| M | Toggle Manual / Auto |
| MANUAL / AUTO button | Toggle Manual / Auto |
| Q | Exit |

In Manual mode, the selected controller produces the `DriveCommand`. In Auto
mode, `bc.predictor.Predictor` produces the same command type from the latest
camera frame. The GUI shows the active mode, camera state, model name, device,
and inference time.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

The tests cover dataset consistency, frame-command matching, camera
reconnection, cleanup behavior, GUI dimensions, behavior-cloning artifacts,
training, evaluation, prediction, and Manual/Auto mode switching.

## Connection troubleshooting

| Message | Meaning and first checks |
| --- | --- |
| `Broken pipe` | The connection broke while writing. Check ESP32 power, restart, and server state. |
| `No route to host` | The host is unreachable. Check Wi-Fi, ESP32 address, routing, and power. |
| Camera timeout | Stream data did not arrive in time. Check the camera endpoint and ESP32 state. |

Both live clients reconnect after connection failures. The display keeps the
last valid image visible and marks it `STALE` or `OFFLINE` while reconnecting.

## License

Copyright (c) 2026 ZFTTO.

This project uses the custom **Banana AutoPilot Non-Commercial License 1.0**,
not the MIT License. Non-commercial learning, teaching, experimentation,
research, modification, and redistribution are allowed under the conditions in
[LICENSE](LICENSE). Commercial use requires prior written permission from the
copyright holder.
