# 🍌 Banana AutoPilot

<p align="center">
  <img
    src="docs/assets/banana-autopilot-overview.png"
    alt="LULULAB Banana Car and Banana AutoPilot"
    width="560"
  >
</p>

<p align="center">
  <img
    src="docs/assets/banana-car-overhead.jpg"
    alt="Banana Car on the driving track"
    height="210"
  >
  &nbsp;&nbsp;
  <img
    src="docs/assets/banana-car-track.jpg"
    alt="Banana Car, controller, and computer"
    height="210"
  >
</p>

Banana AutoPilot is an educational, off-board autonomous-driving project for
an ESP32-S3 RC car. The ESP32 handles the camera, motor, and steering servo;
your PC handles data collection, CNN training, model inference,
and vehicle commands.

> **Non-commercial use only.** Commercial use requires prior written
> permission. See [LICENSE](LICENSE).

## 1. Introduction

The project teaches one complete behavior-cloning workflow:

```text
STEP 1 — TEACH BY DRIVING
Drive, collect data, and replay the recorded session.

STEP 2 — TRAIN THE MODEL
Train and evaluate a CNN, then export a portable model artifact.

STEP 3 — LET THE MODEL DRIVE
Run the CNN on your PC and start AI driving.
```

The AI does **not** run on the ESP32. Training may run locally or in Google
Colab, while live inference runs on the computer connected to the car.

Included workflows:

| Workflow | Purpose |
| --- | --- |
| `workflows.recording` | Drive manually and collect camera/command samples |
| `workflows.replay` | Inspect a recorded session without connecting the car |
| `bc.training` | Train and export a behavior-cloning CNN locally |
| Colab Notebook tutorial | Learn the training pipeline step by step |
| `workflows.autonomous_driving` | Start or stop AI driving with the keyboard |

## 2. How It Works

### Off-board architecture

```text
               ┌────────────────────────────────┐
               │  Keyboard / Switch Controller  │
               └───────────────┬────────────────┘
                               │
                    Keyboard / Bluetooth
                               ▼
┌────────────────────────────────────────────────────────────┐
│                          YOUR PC                           │
│                  macOS / Windows / Linux                   │
│                                                            │
│   Display Camera · Collect / Replay · CNN · DriveCommand   │
└──────────────────┬──────────────────────▲──────────────────┘
                   │                      │
         Wi-Fi / WebSocket      Wi-Fi / HTTP MJPEG
          control command            camera image
                   │                      │
                   ▼                      │
┌──────────────────┴──────────────────────┴──────────────────┐
│                       ESP32-S3 CAR                         │
│                                                            │
│              Camera · Motor · Steering Servo               │
└────────────────────────────────────────────────────────────┘
```

| Data | Direction | Transport |
| --- | --- | --- |
| Camera image | ESP32 → YOUR PC | HTTP MJPEG |
| Throttle and steering command | YOUR PC → ESP32 | WebSocket |
| Switch input | Controller → YOUR PC | Bluetooth / Pygame |

### From Human Driving to AI Driving

The hardware stays the same. Only the source of the driving command changes:

```text
BEFORE TRAINING — HUMAN DRIVING
Keyboard / Switch → YOUR PC → DriveCommand → WebSocket → ESP32 → Motor + Servo

AFTER TRAINING — AI DRIVING
ESP32 Camera → YOUR PC CNN → DriveCommand → WebSocket → ESP32 → Motor + Servo
```

Before training, a person controls the car. After training, the CNN produces
the throttle and steering commands.

## 3. Before You Start

### Datasets
Public demonstration datasets for training Behavior‑Cloning models are available at:
[Banana_AutoPilot_Datasets](https://github.com/ZFTTO/Banana_AutoPilot_Datasets)

Download these dataset sessions and place them into your local dataset folder before starting training.

### Hardware

- An ESP32-S3 RC car with a camera, motor, and steering servo
- A macOS, Windows x64, or Linux computer
- A keyboard or compatible Nintendo Switch controller
- The [Banana Car ESP32-S3 firmware](https://github.com/ZFTTO/Banana_Car)

The firmware is maintained in the separate
[ZFTTO/Banana_Car](https://github.com/ZFTTO/Banana_Car) repository. Flash the
firmware to the ESP32-S3 before running the live collection or AI-driving
workflows.

### Where each part runs

| Task | Your PC | Google Colab | ESP32 |
| --- | --- | --- | --- |
| Manual driving | Yes | No | Executes commands |
| Data collection | Yes | No | Sends images |
| Replay | Yes | No | Not required |
| CNN training | Optional | Recommended for teaching | No |
| AI inference | Yes | No | Executes commands |

Google Colab is used only for training. It does not connect directly to the
vehicle. A Colab-trained model must be copied back to your PC.

### Default network endpoints

| Setting | Default |
| --- | --- |
| ESP32 host | `192.168.4.1` |
| Camera stream | `http://192.168.4.1:81/stream` |
| Vehicle control | `ws://192.168.4.1:80/ws` |

Connect your PC to a network that can reach these endpoints
before running a live workflow.

## 4. Installation

### Requirements

- Python 3.12.x for local command-line applications
- [uv](https://docs.astral.sh/uv/)
- Git

The locked environment supports macOS on Apple Silicon or Intel, Windows x64,
and Linux on x64 or ARM64. Windows on ARM is not included because the pinned
PyTorch release does not provide a matching wheel.

### Clone and install

```bash
git clone https://github.com/ZFTTO/Banana_AutoPilot.git
cd Banana_AutoPilot
uv sync --locked
```

Select the project interpreter in VS Code:

- macOS / Linux: `.venv/bin/python`
- Windows: `.venv\Scripts\python.exe`

Do not copy `.venv` between computers. Run `uv sync --locked` on each computer
so uv installs the correct platform-specific packages.

## 5. Step 1: Drive, Collect & Replay Data

Drive the RC car and record camera images with your steering and throttle commands to create a training dataset.

### 5.1 Connect the Car and Controller

1. Power on the ESP32-S3 car.
2. Connect your PC to the car's Wi-Fi network.
3. Choose your controller:
   - **Keyboard:** No pairing is required. Keep the Pygame window focused while driving.
   - **Joy-Con:** Pair it with your PC through Bluetooth before starting the workflow.

### 5.2 Choose an input device

Keyboard:

```bash
uv run python -m workflows.recording --controller keyboard
```

Nintendo Switch controller:

```bash
uv run python -m workflows.recording --controller switch
```

### Keyboard controls

| Key | Action |
| --- | --- |
| W / S | Positive / negative throttle |
| A / D | Steer left / right |
| R | Start or stop recording |
| Q | Quit |

### Switch controls

The default mapping in `SwitchConfig` is:

| Physical control | Pygame index | Action while collecting |
| --- | --- | --- |
| Left joystick, vertical | Axis `1` | Throttle forward/reverse |
| Right joystick, horizontal | Axis `2` | Steering left/right |
| B button | Button `1` | Start or stop recording |
| A button | Button `0` | Quit |

Pygame axis and button numbers may differ across controller models, operating
systems, and Bluetooth drivers. If the sticks or A/B buttons do not match,
change these values in `SwitchConfig`:

```python
throttle_axis = 1
steering_axis = 2
toggle_recording_button = 1
exit_button = 0
```

The configured `deadzone` prevents small stick drift from producing a command.

### 5.3 Record a session

Vehicle commands continue while recording is off. Starting or stopping the
recorder only decides whether the current image and command are saved.

The GUI reports the camera state:

| Status | Meaning |
| --- | --- |
| `LIVE` | A recent frame is available |
| `WAITING` | Connected, but no frame has arrived |
| `STALE` | The displayed frame is too old |
| `OFFLINE` | The camera is disconnected and reconnecting |

A new `session_*` directory is created each time recording starts. After
several drives, the collected dataset looks like this:

```text
datasets/
├── session_001/
│   ├── images/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   ├── 000003.jpg
│   │   └── ...
│   ├── labels.csv
│   └── metadata.json
├── session_002/
│   ├── images/
│   │   ├── 000001.jpg
│   │   └── ...
│   ├── labels.csv
│   └── metadata.json
└── session_003/
    └── ...
```

| Path | Contents |
| --- | --- |
| `session_001/` | One continuous recording period |
| `images/` | Original JPEG frames received from the ESP32 camera |
| `labels.csv` | The throttle and steering command paired with each image |
| `metadata.json` | Camera, resolution, date, and total-frame summary |

Each row in `labels.csv` represents one training sample:

```csv
frame,image,timestamp,throttle,steering
1,000001.jpg,251201.508190,-0.19677734375,0.09942626953125
2,000002.jpg,251201.559241,-0.205322265625,0.143798828125
```

| Column | Meaning |
| --- | --- |
| `frame` | Sequential frame number inside the session |
| `image` | JPEG filename relative to the session's `images/` directory |
| `timestamp` | Monotonic time when the computer received the camera frame |
| `throttle` | Requested forward/reverse command in `[-1.0, +1.0]` |
| `steering` | Requested left/right command in `[-1.0, +1.0]` |

Images and labels are kept together: a CSV row is written only after its JPEG
is saved successfully. Starting a later session never overwrites an earlier
one; the session number increases automatically.

### 5.4 Replay and inspect

Replay is completely local and never sends a command to the car:

```bash
uv run python -m workflows.replay --session datasets/session_001
```

Optional playback speed:

```bash
uv run python -m workflows.replay --session datasets/session_001 --speed 0.5
```

| Key | Action |
| --- | --- |
| Space | Play / pause; restart at the end |
| Left / Right | Step backward / forward |
| Up / Down | Change speed from 0.125× to 8× |
| Home | Rewind |
| Q / Esc | Quit |

Before training, confirm that:

- Images are clear and correctly ordered.
- Throttle and steering match what the car was doing.
- The dataset includes straight driving, left turns, and right turns.
- Commands contain enough variation for the CNN to learn.
- There are no missing or corrupt images.

## 6. Step 2: Train & Export the CNN

Train a CNN to learn your driving behavior and export the trained model for autonomous driving.

```text
Recorded sessions
       ↓
Preprocess and split data
       ↓
Train and validate CNN
       ↓
Evaluate predictions
       ↓
Export model artifact
```

### 6.1 Google Colab tutorial

Create an archive on the recording computer:

```bash
uv run python -m zipfile -c datasets.zip datasets
```

Upload it to Google Drive:

```text
MyDrive/
└── Banana_AutoPilot_Data/
    └── datasets.zip
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZFTTO/Banana_AutoPilot/blob/main/notebooks/behavior_cloning_tutorial.ipynb)

> You can run this Notebook directly from GitHub.
>
> To keep your changes, notes, parameters, and cell outputs, select
> **File → Save a copy in Drive** before starting.

The Notebook automatically clones the project into temporary Colab storage,
loads `datasets.zip` from Drive, teaches every training stage, and writes the
trained artifact back to Drive.

With the current CNN, training for 10 epochs takes approximately 15 minutes on a Google Colab T4 GPU using a dataset of around 10 sessions. 
The actual time depends on the dataset size and the available Colab runtime.

Colab output:

```text
MyDrive/Banana_AutoPilot_Data/
├── datasets.zip
├── banana_bc_v1.zip
└── models/
    └── banana_bc_v1/
        ├── model.pt
        ├── metadata.json
        ├── metrics.json
        └── plots/
```

### 6.2 Local command-line training

The local trainer uses the same preprocessing, model architecture, and artifact
format:

```bash
uv run python -m bc.training --dataset-directory datasets --output-directory models/banana_bc_v1 --epochs 30
```

Training restores the checkpoint with the lowest validation loss and records
separate throttle and steering errors.

### 6.3 Model artifact

Keep these files together:

```text
models/banana_bc_v1/
├── model.pt            # PyTorch state_dict
├── metadata.json       # Architecture, preprocessing, and output order
├── metrics.json        # Loss, MAE, command statistics, and history
└── plots/              # Evaluation plots
```

The `metadata.json` file allows your PC to reproduce the same
preprocessing that was used during training.

### 6.4 Add a custom model

Add new architectures without removing `banana_cnn_v1`, because existing
artifacts may still depend on it.

> **Important — keep the model identical everywhere:** Colab training/ local
> training, and local inference must use the same model class and the same
> registered architecture name from `bc/model.py`. The `architecture` value in
> `metadata.json` must also match the name accepted by `create_model()` exactly.
> A model may have the same layers but still fail to load if one environment
> calls it `banana_cnn_v1` and another calls it `banana_cnn`. Before training in
> Colab, make sure Colab and the local repository use the same Git commit. After
> updating `bc/model.py` in Colab, restart the runtime so that Python does not
> keep using a cached older version.

In other words, use one architecture name consistently through the complete
workflow:

```text
Colab/local training -> metadata.json -> local create_model() -> local inference
         "my_model"          "my_model"        "my_model"
```

#### Define `MyModel`

Add the model to `bc/model.py` on your pc:

```python
class MyModel(nn.Module):
    """Small example CNN that predicts throttle and steering."""
    """You can replace this with your own architecture for experimentation."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.regressor(features)
```

The inference workflow expects this contract:

```text
Input:        [batch, 3, 240, 320]
Output:       [batch, 2]
Output order: [throttle, steering]
Output range: [-1, 1]
```

#### Register the architecture

Update `create_model()` in `bc/model.py` on your pc:

```python
def create_model(architecture: str = DEFAULT_ARCHITECTURE) -> nn.Module:
    if architecture == DEFAULT_ARCHITECTURE:
        return BananaCnn()
    if architecture == "my_model":
        return MyModel()
    raise ValueError(f"Unknown model architecture: {architecture}")
```

Check the input and output shapes before training:

```python
model = create_model("my_model")
dummy_images = torch.zeros(4, 3, 240, 320)
predictions = model(dummy_images)
assert predictions.shape == (4, 2)
```

If `bc/model.py` was already imported in Colab, restart the runtime after
editing it so Python loads the new class and factory mapping.

#### Train the custom architecture

1.For Colab Notebook, create the model with the registered architecture:

```python
class MyModel(nn.Module):
    """Small example CNN that predicts throttle and steering."""
    """You can replace this with your own architecture for experimentation."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.regressor(features)

mymodel = MyModel()
print(mymodel)
```

train your own model  
```python
model = MyModel().to(DEVICE) # use model = MyModel().to(DEVICE) if you want to experiment with a different architecture BananaCnn().to(DEVICE)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

```

When exporting from the Notebook, use a new artifact name and record the
matching architecture:

```python
metadata = ModelMetadata(
    name="my_model_v1",      # Experiment name, free to change
    architecture="my_model", # MUST MATCH the registered name in create_model()
    preprocessing=preprocessing,
    training={
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
    },
)
```

2.For local training, the current command-line interface does not expose an
`--architecture` option. Start training through `TrainingConfig` instead:

```python
from bc.training import TrainingConfig, train_model

train_model(
    TrainingConfig(
        dataset_directory="datasets",
        output_directory="models/my_model_v1",
        model_name="my_model_v1",
        architecture="my_model",
        epochs=30,
    )
)
```

Changing the architecture normally changes parameter shapes, so train a new
model instead of reusing `banana_cnn_v1` weights.

#### Verify and run the artifact

The exported directory should contain:

```text
models/my_model_v1/
├── model.pt
├── metadata.json
├── metrics.json
└── plots/
```

Verify that production code can reconstruct the model and load its weights:

```python
from bc.predictor import load_predictor

predictor = load_predictor(
    "models/my_model_v1",
    device="cpu",
)
print("Loaded model:", predictor.model_name)
```

The loading flow is:

```text
metadata.json: architecture = my_model_v1
                    ↓
bc/model.py: create MyModel
                    ↓
model.pt: load trained weights
                    ↓
ready-to-use predictor
```

Run the custom artifact with:

```bash
uv run python -m workflows.autonomous_driving --model models/my_model_v1
```

Test a new architecture at low speed in a controlled environment before
normal operation.

## 7. Step 3: Run AI Driving

Your PC uses the trained CNN to predict driving commands from live camera images and sends them to the ESP32 to control the car.

models/banana_bc_v0, models/banana_bc_v0.5, models/banana_bc_v99 are the given example artifact.
you can use the Colab-trained `banana_bc_v1` or any other model you trained yourself.

### 7.1 Install the artifact

If the model was trained in Colab, extract `banana_bc_v1.zip` into:

```text
models/banana_bc_v1/
```

The directory must contain at least `model.pt` and `metadata.json`.

Your folder should look like this:

```text
models/banana_bc_v1/
├── model.pt
├── metadata.json
├── metrics.json
└── plots/
```

### 7.2 Start driving

```bash
uv run python -m workflows.autonomous_driving --model models/banana_bc_v1
```

The workflow always starts in `STOPPED` mode.

### Autodrive controls

| Key | Action |
| --- | --- |
| Space | Toggle between `AUTODRIVE` and `STOPPED` |
| Q | Quit |

The Pygame window must remain focused. Starting Autodrive requires a live
camera stream. If the camera becomes offline or stale, or inference fails, the
workflow automatically returns to `STOPPED` and sends a zero command.

```text
STOPPED command source:   Zero DriveCommand
AUTODRIVE command source: CNN predictor
```

The GUI throttle and steering bars show the command that is being sent. If the
bars move but the car does not, inspect the WebSocket connection or firmware.

## 8. Troubleshooting

### Vehicle connection

| Message or symptom | Meaning and first checks |
| --- | --- |
| `No route to host` | Check car Wi-Fi, ESP32 address, routing, and power |
| `Broken pipe` | The connection closed while sending; restart and check the ESP32 server |
| Camera timeout | Confirm `http://192.168.4.1:81/stream` and camera state |
| `OFFLINE` / `STALE` | The last image is old; wait for reconnect or restart the ESP32 |

### Autodrive control

| Symptom | Check |
| --- | --- |
| Space does not start Autodrive | Focus the Pygame window and confirm the camera status is `LIVE` |
| Autodrive immediately stops | Check for `OFFLINE` / `STALE` camera status or an inference error |
| GUI bars move but car does not | Check WebSocket connection and ESP32 firmware |

### Google Colab

| Symptom | Check |
| --- | --- |
| Project not found | Reopen the latest Notebook from the GitHub Colab badge |
| `datasets.zip` not found | Upload it to `MyDrive/Banana_AutoPilot_Data/` |
| Old Notebook content | A Drive copy does not update automatically; reopen the GitHub version |

### Replay and Bluetooth controllers

Replay accepts only window-close and keyboard events. Controller events are
blocked because Pygame 2.6.1 can fail while converting some registered
Bluetooth events on macOS and Windows. This does not affect Switch polling in
the recording workflow.

## 9. Advanced Topics

### Project structure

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
│   └── autonomous_driving.py       # Start / stop AI driving
├── notebooks/
│   ├── behavior_cloning_tutorial.ipynb
│   └── colab_environment_test.ipynb
├── datasets/                       # Recorded sessions
├── models/                         # Generated model artifacts
├── tests/
├── pyproject.toml
└── LICENSE
```

Responsibilities remain intentionally narrow:

- `configs/` contains values a user may change.
- `core/` contains reusable hardware, data, and GUI components.
- `workflows/` coordinates components into runnable applications.
- `bc/` contains the production behavior-cloning pipeline.
- `notebooks/` teaches and verifies compatibility with `bc/`.

### Configuration groups

| Configuration | Purpose |
| --- | --- |
| `Esp32Config` | Host, ports, and endpoint paths |
| `ControllerConfig` | Keyboard or Switch selection |
| `SwitchConfig` | Joystick axes, button numbers, and deadzone |
| `RuntimeConfig` | Camera, WebSocket, reconnect, and timeout values |
| `RecordingConfig` | Dataset location and frame matching |
| `InferenceConfig` | Model directory and PyTorch device |
| `DisplayConfig` | Shared GUI dimensions |

### Shared GUI

Collect, Replay, and Drive use the same `814×622` Integrated HUD:

- `720×540` interpolated 4:3 camera image
- `94px` throttle rail on the right
- one steering indicator at the bottom of the image
- `82px` information footer

Display interpolation does not change the JPEG images stored in the dataset.

### Dataset consistency

The recorder uses the newest camera frame and only writes a sample when the
frame is recent enough for the current command. A CSV row is added only after
its JPEG is written successfully. This reduces old-image/new-command label
mismatches and prevents labels from referencing missing images.

### Independent evaluation

Final MAE/RMSE should be calculated on sessions that were not used for training
or validation:

```text
datasets/test/
└── session_101/
```

```bash
uv run python -m bc.evaluation --model models/banana_bc_v1 --test-dataset datasets/test
```

Reusing training sessions here would produce overly optimistic metrics.

### Tests

```bash
uv run python -m unittest discover -s tests -v
```

The tests cover dataset consistency, frame-command matching, camera
reconnection, cleanup behavior, GUI dimensions, model artifacts, training,
evaluation, prediction, and Autodrive/Stopped mode switching.

## 10. License

Copyright (c) 2026 ZFTTO.

This project uses the custom **Banana AutoPilot Non-Commercial License 1.0**,
not the MIT License. Non-commercial learning, teaching, experimentation,
research, modification, and redistribution are allowed under the conditions in
[LICENSE](LICENSE). Commercial use requires prior written permission from the
copyright holder.
