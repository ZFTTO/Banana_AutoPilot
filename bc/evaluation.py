"""Evaluate exported models and create teaching-friendly plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from bc.artifact import METRICS_FILENAME, load_artifact, write_metrics
from bc.data import DrivingDataset, discover_sessions
from bc.predictor import resolve_device
from core.dataset import load_session


def _save_comparison_plot(
    targets: np.ndarray,
    predictions: np.ndarray,
    label: str,
    destination: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(targets, label="Target", linewidth=1.5)
    axis.plot(predictions, label="Prediction", linewidth=1.2)
    axis.set_title(f"{label.title()} target vs prediction")
    axis.set_xlabel("Validation sample")
    axis.set_ylabel(label.title())
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def evaluate_model(
    artifact_directory: str | Path,
    test_dataset_directory: str | Path,
    device: str = "auto",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate an artifact against independent test sessions."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    resolved_device = resolve_device(device)
    artifact = load_artifact(artifact_directory, resolved_device)
    sessions = discover_sessions(test_dataset_directory)
    frames = tuple(frame for session in sessions for frame in load_session(session))
    dataset = DrivingDataset(frames, artifact.metadata.preprocessing)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, batch_targets in loader:
            output = artifact.model(images.to(resolved_device)).cpu()
            predictions.append(output)
            targets.append(batch_targets)

    prediction_array = torch.cat(predictions).numpy()
    target_array = torch.cat(targets).numpy()
    errors = prediction_array - target_array
    mae = np.abs(errors).mean(axis=0)
    rmse = np.sqrt(np.square(errors).mean(axis=0))
    evaluation_metrics: dict[str, Any] = {
        "test_frames": len(dataset),
        "throttle_mae": float(mae[0]),
        "steering_mae": float(mae[1]),
        "throttle_rmse": float(rmse[0]),
        "steering_rmse": float(rmse[1]),
    }

    plots_directory = Path(artifact_directory) / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    _save_comparison_plot(
        target_array[:, 0],
        prediction_array[:, 0],
        "throttle",
        plots_directory / "throttle_comparison.png",
    )
    _save_comparison_plot(
        target_array[:, 1],
        prediction_array[:, 1],
        "steering",
        plots_directory / "steering_comparison.png",
    )

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(errors[:, 0], bins=30, alpha=0.65, label="Throttle")
    axis.hist(errors[:, 1], bins=30, alpha=0.65, label="Steering")
    axis.set_title("Prediction error distribution")
    axis.set_xlabel("Prediction - target")
    axis.legend()
    figure.tight_layout()
    figure.savefig(plots_directory / "error_distribution.png", dpi=140)
    plt.close(figure)

    combined_metrics = dict(artifact.metrics)
    combined_metrics["evaluation"] = evaluation_metrics
    write_metrics(artifact_directory, combined_metrics)
    return evaluation_metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Banana AutoPilot model artifact."
    )
    parser.add_argument("--model", default="models/banana_bc_v1")
    parser.add_argument(
        "--test-dataset",
        type=Path,
        required=True,
        help="Session directory not used for model training or validation",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    try:
        metrics = evaluate_model(
            args.model,
            args.test_dataset,
            args.device,
            args.batch_size,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Evaluation error: {error}\n")
    print(json.dumps(metrics, indent=2))
    print(f"Updated {Path(args.model) / METRICS_FILENAME}")


if __name__ == "__main__":
    main()
