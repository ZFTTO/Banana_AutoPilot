"""Shared local and Colab behavior-cloning training workflow."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bc.artifact import ModelMetadata, save_artifact
from bc.data import (
    DrivingDataset,
    PreprocessingConfig,
    command_statistics,
    discover_sessions,
    split_sessions,
    validate_command_variation,
)
from bc.model import DEFAULT_ARCHITECTURE, create_model
from bc.predictor import resolve_device


@dataclass(frozen=True)
class TrainingConfig:
    dataset_directory: str | Path = "datasets"
    output_directory: str | Path = "models/banana_bc_v1"
    model_name: str = "banana_bc_v1"
    architecture: str = DEFAULT_ARCHITECTURE
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001
    validation_ratio: float = 0.2
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42
    preprocessing: PreprocessingConfig = PreprocessingConfig()

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if not 0.0 < self.validation_ratio < 1.0:
            raise ValueError("validation_ratio must be between 0 and 1")
        self.preprocessing.validate()


@dataclass(frozen=True)
class TrainingResult:
    artifact_directory: Path
    metrics: dict[str, Any]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_absolute_error = torch.zeros(2, dtype=torch.float64)
    total_samples = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(images)
            loss = loss_function(predictions, targets)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = targets.shape[0]
            total_loss += float(loss.detach()) * batch_size
            total_absolute_error += (
                (predictions.detach() - targets).abs().sum(dim=0).cpu().double()
            )
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training loader produced no samples")
    mean_absolute_error = total_absolute_error / total_samples
    return (
        total_loss / total_samples,
        float(mean_absolute_error[0]),
        float(mean_absolute_error[1]),
    )


def train_model(config: TrainingConfig) -> TrainingResult:
    """Train a model and export the same artifact locally or in Colab."""
    config.validate()
    _seed_everything(config.seed)
    device = resolve_device(config.device)

    sessions = discover_sessions(config.dataset_directory)
    split = split_sessions(sessions, config.validation_ratio, config.seed)
    all_frames = split.train_frames + split.validation_frames
    validate_command_variation(all_frames)
    label_statistics = command_statistics(all_frames)
    training_dataset = DrivingDataset(split.train_frames, config.preprocessing)
    validation_dataset = DrivingDataset(
        split.validation_frames,
        config.preprocessing,
    )

    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "persistent_workers": config.num_workers > 0,
        "pin_memory": device.type == "cuda",
    }
    training_loader = DataLoader(
        training_dataset,
        shuffle=True,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    model = create_model(config.architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_validation_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, config.epochs + 1):
        train_loss, train_throttle_mae, train_steering_mae = _run_epoch(
            model,
            training_loader,
            loss_function,
            device,
            optimizer,
        )
        validation_loss, throttle_mae, steering_mae = _run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
        )
        epoch_metrics: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_throttle_mae": train_throttle_mae,
            "train_steering_mae": train_steering_mae,
            "validation_loss": validation_loss,
            "validation_throttle_mae": throttle_mae,
            "validation_steering_mae": steering_mae,
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:03d}/{config.epochs:03d} | "
            f"train {train_loss:.5f} | val {validation_loss:.5f} | "
            f"throttle MAE {throttle_mae:.4f} | "
            f"steering MAE {steering_mae:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    metrics: dict[str, Any] = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "training_frames": len(training_dataset),
        "validation_frames": len(validation_dataset),
        "command_statistics": label_statistics,
        "history": history,
    }
    metadata = ModelMetadata(
        name=config.model_name,
        architecture=config.architecture,
        preprocessing=config.preprocessing,
        training={
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "validation_ratio": config.validation_ratio,
            "seed": config.seed,
            "sessions": [path.name for path in sessions],
        },
    )
    artifact_directory = save_artifact(
        model,
        config.output_directory,
        metadata,
        metrics,
    )
    print(f"Saved best model from epoch {best_epoch} to {artifact_directory}")
    return TrainingResult(artifact_directory, metrics)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Banana AutoPilot behavior-cloning model."
    )
    parser.add_argument("--dataset-directory", default="datasets")
    parser.add_argument("--output-directory", default="models/banana_bc_v1")
    parser.add_argument("--model-name", default="banana_bc_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        train_model(
            TrainingConfig(
                dataset_directory=args.dataset_directory,
                output_directory=args.output_directory,
                model_name=args.model_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                validation_ratio=args.validation_ratio,
                num_workers=args.num_workers,
                device=args.device,
                seed=args.seed,
            )
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Training error: {error}\n")


if __name__ == "__main__":
    main()
