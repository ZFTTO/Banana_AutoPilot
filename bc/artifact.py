"""Save and load portable behavior-cloning model directories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from bc.data import PreprocessingConfig
from bc.model import DEFAULT_ARCHITECTURE, create_model


ARTIFACT_FORMAT_VERSION = 1
MODEL_FILENAME = "model.pt"
METADATA_FILENAME = "metadata.json"
METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True)
class ModelMetadata:
    name: str = "banana_bc_v1"
    architecture: str = DEFAULT_ARCHITECTURE
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    outputs: tuple[str, str] = ("throttle", "steering")
    format_version: int = ARTIFACT_FORMAT_VERSION
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    training: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["outputs"] = list(self.outputs)
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ModelMetadata:
        try:
            metadata = cls(
                name=str(values["name"]),
                architecture=str(values["architecture"]),
                preprocessing=PreprocessingConfig.from_dict(
                    values["preprocessing"]
                ),
                outputs=tuple(str(value) for value in values["outputs"]),
                format_version=int(values["format_version"]),
                created_at=str(values["created_at"]),
                training=dict(values.get("training", {})),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid model metadata") from error
        metadata.validate()
        return metadata

    def validate(self) -> None:
        if self.format_version != ARTIFACT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported artifact format version: {self.format_version}"
            )
        if self.outputs != ("throttle", "steering"):
            raise ValueError("Model outputs must be throttle followed by steering")
        self.preprocessing.validate()


@dataclass(frozen=True)
class LoadedArtifact:
    directory: Path
    model: nn.Module
    metadata: ModelMetadata
    metrics: dict[str, Any]


def save_artifact(
    model: nn.Module,
    directory: str | Path,
    metadata: ModelMetadata,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save weights plus readable metadata and metrics."""
    metadata.validate()
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), destination / MODEL_FILENAME)
    (destination / METADATA_FILENAME).write_text(
        json.dumps(metadata.to_dict(), indent=2),
        encoding="utf-8",
    )
    write_metrics(destination, metrics or {})
    return destination


def write_metrics(directory: str | Path, metrics: dict[str, Any]) -> None:
    (Path(directory) / METRICS_FILENAME).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )


def load_artifact(
    directory: str | Path,
    device: str | torch.device = "cpu",
) -> LoadedArtifact:
    """Load a model artifact and validate its complete contract."""
    source = Path(directory)
    metadata_path = source / METADATA_FILENAME
    model_path = source / MODEL_FILENAME
    if not metadata_path.is_file():
        raise ValueError(f"Missing model metadata: {metadata_path}")
    if not model_path.is_file():
        raise ValueError(f"Missing model weights: {model_path}")

    try:
        metadata_values = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read model metadata: {metadata_path}") from error
    metadata = ModelMetadata.from_dict(metadata_values)

    model = create_model(metadata.architecture)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    metrics_path = source / METRICS_FILENAME
    metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read model metrics: {metrics_path}") from error

    return LoadedArtifact(source, model, metadata, metrics)
