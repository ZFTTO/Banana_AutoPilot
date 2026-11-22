"""Load recorded sessions and apply shared image preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core.dataset import RecordedFrame, load_session


@dataclass(frozen=True)
class PreprocessingConfig:
    """Image transformation stored with every trained model."""

    width: int = 320
    height: int = 240
    color_space: str = "RGB"
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> PreprocessingConfig:
        try:
            return cls(
                width=int(values["width"]),
                height=int(values["height"]),
                color_space=str(values["color_space"]),
                mean=tuple(float(value) for value in values["mean"]),
                std=tuple(float(value) for value in values["std"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid preprocessing metadata") from error

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Input width and height must be positive")
        if self.color_space != "RGB":
            raise ValueError("Only RGB model input is currently supported")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("Image normalization requires three channels")
        if any(value <= 0 for value in self.std):
            raise ValueError("Normalization standard deviations must be positive")


@dataclass(frozen=True)
class DatasetSplit:
    train_frames: tuple[RecordedFrame, ...]
    validation_frames: tuple[RecordedFrame, ...]


def command_statistics(frames: Sequence[RecordedFrame]) -> dict[str, float | int]:
    """Summarize label coverage before a training run."""
    if not frames:
        raise ValueError("Cannot summarize an empty frame sequence")
    commands = np.array(
        [(frame.throttle, frame.steering) for frame in frames],
        dtype=np.float64,
    )
    return {
        "frames": len(frames),
        "unique_commands": len({tuple(row) for row in commands}),
        "throttle_min": float(commands[:, 0].min()),
        "throttle_max": float(commands[:, 0].max()),
        "throttle_std": float(commands[:, 0].std()),
        "steering_min": float(commands[:, 1].min()),
        "steering_max": float(commands[:, 1].max()),
        "steering_std": float(commands[:, 1].std()),
    }


def validate_command_variation(frames: Sequence[RecordedFrame]) -> None:
    """Reject a dataset that cannot teach either driving output."""
    statistics = command_statistics(frames)
    if statistics["unique_commands"] < 2:
        raise ValueError(
            "All dataset commands are identical. Record throttle and steering "
            "changes before training."
        )


def discover_sessions(dataset_directory: str | Path) -> list[Path]:
    """Find valid session directories in a dataset directory."""
    root = Path(dataset_directory)
    if (root / "labels.csv").is_file():
        return [root]
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    sessions = sorted(
        path
        for path in root.glob("session_*")
        if path.is_dir() and (path / "labels.csv").is_file()
    )
    if not sessions:
        raise ValueError(f"No session_* directories found in {root}")
    return sessions


def split_sessions(
    session_paths: Sequence[Path],
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> DatasetSplit:
    """Split by session when possible, otherwise split the single session."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    if not session_paths:
        raise ValueError("At least one session is required")

    sessions = [(path, tuple(load_session(path))) for path in session_paths]
    generator = random.Random(seed)

    if len(sessions) >= 2:
        shuffled = sessions.copy()
        generator.shuffle(shuffled)
        validation_count = max(1, round(len(shuffled) * validation_ratio))
        validation_count = min(validation_count, len(shuffled) - 1)
        validation_sessions = shuffled[:validation_count]
        training_sessions = shuffled[validation_count:]
        return DatasetSplit(
            train_frames=tuple(
                frame for _, frames in training_sessions for frame in frames
            ),
            validation_frames=tuple(
                frame for _, frames in validation_sessions for frame in frames
            ),
        )

    frames = list(sessions[0][1])
    generator.shuffle(frames)
    if len(frames) == 1:
        return DatasetSplit((frames[0],), (frames[0],))

    validation_count = max(1, round(len(frames) * validation_ratio))
    validation_count = min(validation_count, len(frames) - 1)
    return DatasetSplit(
        train_frames=tuple(frames[validation_count:]),
        validation_frames=tuple(frames[:validation_count]),
    )


def preprocess_frame(
    frame_bgr: np.ndarray,
    config: PreprocessingConfig,
) -> torch.Tensor:
    """Convert one OpenCV BGR frame into a normalized CHW tensor."""
    config.validate()
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")

    resized = cv2.resize(
        frame_bgr,
        (config.width, config.height),
        interpolation=cv2.INTER_AREA,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255.0)
    image = image.permute(2, 0, 1)
    mean = torch.tensor(config.mean, dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(config.std, dtype=image.dtype).view(3, 1, 1)
    return (image - mean) / std


class DrivingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch dataset backed by validated Banana AutoPilot frames."""

    def __init__(
        self,
        frames: Iterable[RecordedFrame],
        preprocessing: PreprocessingConfig | None = None,
    ) -> None:
        self.frames = tuple(frames)
        if not self.frames:
            raise ValueError("DrivingDataset requires at least one frame")
        self.preprocessing = preprocessing or PreprocessingConfig()
        self.preprocessing.validate()

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.frames[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode image: {sample.image_path}")
        target = torch.tensor(
            [sample.throttle, sample.steering],
            dtype=torch.float32,
        )
        return preprocess_frame(image, self.preprocessing), target
