"""Public runtime interface for behavior-cloning inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bc.artifact import LoadedArtifact, load_artifact
from bc.data import preprocess_frame
from core.command import DriveCommand


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/cpu/mps/cuda into an available PyTorch device."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unknown inference device: {requested}")
    return torch.device(requested)


class Predictor:
    """Turn one OpenCV frame into the shared DriveCommand type."""

    def __init__(self, artifact: LoadedArtifact, device: torch.device) -> None:
        self._artifact = artifact
        self._device = device

    @property
    def model_name(self) -> str:
        return self._artifact.metadata.name

    @property
    def device_name(self) -> str:
        return str(self._device)

    def predict(self, frame_bgr: np.ndarray) -> DriveCommand:
        image = preprocess_frame(
            frame_bgr,
            self._artifact.metadata.preprocessing,
        ).unsqueeze(0).to(self._device)

        with torch.inference_mode():
            output = self._artifact.model(image)[0].detach().cpu()
        return DriveCommand(
            throttle=float(output[0]),
            steering=float(output[1]),
        )


def load_predictor(
    artifact_directory: str | Path,
    device: str = "auto",
) -> Predictor:
    resolved_device = resolve_device(device)
    artifact = load_artifact(artifact_directory, resolved_device)
    return Predictor(artifact, resolved_device)
