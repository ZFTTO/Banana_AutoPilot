# 🍌 Banana AutoPilot

Banana AutoPilot is an educational ESP32-S3 driving project. It records camera images and manual driving commands on a local computer, replays datasets locally, and uses Google Colab notebooks to teach behavior cloning.

**Non-commercial use only.** Commercial use requires prior written permission. See [LICENSE](LICENSE).

## Workflow

```text
ESP32 vehicle
    │ camera images + vehicle control
    ▼
VS Code on the local computer
    Record → Replay and inspect → Export a dataset
                                      │
                                      ▼
                              Google Colab notebook
                              Learn and train a model
```

Google Colab is treated as the teaching environment. Hardware communication, data recording, replay, and future model inference belong in this repository.

## Current status

| Part | Status |
| --- | --- |
| Camera streaming | Implemented with automatic reconnection |
| Keyboard / Switch controller | Implemented |
| Vehicle commands | Implemented with a stop command during shutdown |
| Dataset recording | Implemented |
| Dataset replay | Implemented; no vehicle connection required |
| Colab tutorial | Draft notebook |
| Behavior-cloning model and training | Not implemented yet |
| Autonomous driving | Not implemented yet |

## Project structure

```text
Banana_AutoPilot/
├── configs/
│   └── settings.py                 # All editable application settings
├── core/
│   ├── camera.py                   # Receive and decode camera frames
│   ├── command.py                  # Throttle and steering command
│   ├── controller.py               # Read keyboard or Switch input
│   ├── dataset.py                  # Write and load recording sessions
│   ├── display.py                  # Draw the live recording window
│   └── vehicle.py                  # Send commands over WebSocket
├── workflows/
│   ├── recording.py                # Coordinate one recording session
│   └── replay.py                   # Play a recorded session
├── notebooks/
│   ├── behavior_cloning_tutorial.ipynb
│   └── colab_environment_test.ipynb
├── experiments/
│   └── display_demo.py             # Manual display experiment
├── bc/                                 # Future shared model code
├── datasets/                           # Recorded sessions
├── tests/                              # Tests grouped by component
├── pyproject.toml
└── LICENSE
```

The dependency direction is simple:

```text
configs → core → workflows
                  ↘ tests
```

- `configs/` contains values that a user may change.
- `core/` contains reusable components with one responsibility each.
- `workflows/` connects those components into a runnable program.
- `notebooks/` teaches training; it is not used to control the vehicle.
- `experiments/` contains optional manual checks, not production code or automated tests.

`ControllerState` contains a `DriveCommand` plus an optional action. The command is sent to the vehicle and saved with the camera frame. Actions such as “toggle recording” and “exit” control the application; they are not sent to the vehicle.

## Setup

Python 3.12 or later is required. Run commands from the repository root.

```bash
git clone https://github.com/ZFTTO/Banana_AutoPilot.git
cd Banana_AutoPilot
uv sync
```

In VS Code, select the Python interpreter inside `.venv`.

Recording requires a compatible ESP32-S3 vehicle. The firmware is not included. By default, the project expects an MJPEG camera stream and a WebSocket vehicle-control endpoint.

## Configuration

All settings are in `configs/settings.py`.

Default connection settings:

| Setting | Default |
| --- | --- |
| ESP32 host | `192.168.4.1` |
| Camera stream | `http://192.168.4.1:81/stream` |
| Vehicle control | `ws://192.168.4.1:80/ws` |

Choose the controller with `ControllerConfig.mode`:

```python
mode: Literal["keyboard", "switch"] = "keyboard"
```

The same file contains key names, controller axes, recording timing, reconnect timing, the dataset directory, and the shared GUI dimensions.

## Record a driving session

1. Connect the computer to a network that can reach the ESP32.
2. Check `configs/settings.py`.
3. Start the recorder:

   ```bash
   uv run python -m workflows.recording
   ```

Keep the Pygame window focused when using the keyboard.

| Key | Action |
| --- | --- |
| W / S | Positive / negative throttle |
| A / D | Left / right steering |
| R | Start or stop a recording session |
| Q | Exit |

Driving commands are sent even when recording is off. Each press of R starts or stops a dataset session. During shutdown, the workflow tries to confirm that a zero-throttle, zero-steering command was written before closing the connection. The ESP32 firmware should also stop the vehicle when commands time out, because the computer cannot deliver a stop command after a network failure.

The recorder consumes the newest queued frame. It only records a successfully decoded frame that arrived after the current command was sampled and is no older than `RecordingConfig.maximum_frame_age`. This reduces old-image/new-command label mismatches.

The live display reports:

| Status | Meaning |
| --- | --- |
| `LIVE` | A recent camera frame is available |
| `WAITING` | Connected, but no frame has arrived yet |
| `STALE` | The displayed frame is too old |
| `OFFLINE` | The camera stream is disconnected and reconnecting |

Collect and Replay use the same `814×622` Integrated HUD: a `720×540` interpolated 4:3 image, a `94px` right-hand Throttle rail, and a compact `82px` single-row footer. Steering appears as one translucent control at the bottom of the image. Display scaling does not change the JPEG files saved in the dataset.

## Replay a session

Replay is local and never sends a vehicle command.

```bash
uv run python -m workflows.replay --session datasets/session_001
```

Start at half speed:

```bash
uv run python -m workflows.replay --session datasets/session_001 --speed 0.5
```

| Key | Action |
| --- | --- |
| Space | Play / pause; restart after the last frame |
| Left / Right | Step backward / forward and pause |
| Up / Down | Change speed from 0.125× to 8× |
| Home | Rewind |
| Q / Esc | Exit |

The replay command validates CSV columns, numbers, timestamp order, image paths, and missing images before playback.

Replay uses the same interpolated image size and command bars as Collect. Its lower information panel keeps the frame position, playback speed, and keyboard hints visible.

## Dataset format

```text
datasets/session_001/
├── images/
│   ├── 000001.jpg
│   └── ...
├── labels.csv
└── metadata.json
```

`labels.csv` contains:

```csv
frame,image,timestamp,throttle,steering
1,000001.jpg,251201.508190,-0.19677734375,0.09942626953125
```

- `image` is relative to the session's `images/` directory.
- `timestamp` is the computer's monotonic receive time, not a wall-clock date or camera capture timestamp.
- `throttle` and `steering` are requested commands, not measured vehicle state.
- `metadata.json` is written when recording stops.
- A CSV row is added only after its image is written successfully. If the label write fails, the new image is removed to avoid an incomplete sample.

## Colab teaching workflow

`notebooks/behavior_cloning_tutorial.ipynb` is the teaching notebook. The intended flow is:

1. Upload one or more complete session directories.
2. Inspect labels and example images.
3. Explain preprocessing, model structure, loss, and optimization.
4. Split data by session where possible so neighboring frames do not leak across train and validation sets.
5. Train and evaluate the model.
6. Export weights together with preprocessing and model settings.

The current notebook is still a draft, and the reusable `bc/` model code has not been implemented. There is no working autonomous-driving command yet.

## Tests and experiments

Run the automated tests:

```bash
uv run python -m unittest discover -s tests -v
```

Open the display without hardware:

```bash
uv run python -m experiments.display_demo
```

Automated checks belong in `tests/`. Temporary manual checks belong in `experiments/`; this prevents files named `test*.py` at the project root from looking like official tests.

## Connection troubleshooting

| Message | Meaning and first checks |
| --- | --- |
| `Broken pipe` | The connection broke while writing. Check for an ESP32 restart, server disconnect, or network interruption. |
| `No route to host` | The host is unreachable. Check Wi-Fi, the ESP32 address, and device power. |
| Camera timeout | No stream data arrived before the timeout. Check the endpoint and ESP32 camera state. |

Both the camera and vehicle clients reconnect after a connection failure. The last valid image remains visible with `STALE` or `OFFLINE` while the camera reconnects.

## License

Copyright (c) 2026 ZFTTO.

This project uses the custom **Banana AutoPilot Non-Commercial License 1.0**, not the MIT License. Non-commercial use, modification, and redistribution are allowed under the conditions in [LICENSE](LICENSE). Commercial use, including paid products, services, and training, requires prior written permission from the copyright holder.
