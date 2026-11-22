"""Neural-network architectures used by behavior cloning."""

from __future__ import annotations

import torch
from torch import nn


DEFAULT_ARCHITECTURE = "banana_cnn_v1"


class BananaCnn(nn.Module):
    """Compact CNN that predicts throttle and steering in [-1, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2),
            nn.ELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, 100),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Linear(50, 2),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.features(images))


def create_model(architecture: str = DEFAULT_ARCHITECTURE) -> nn.Module:
    """Create a model from the stable architecture name in metadata."""
    if architecture == DEFAULT_ARCHITECTURE:
        return BananaCnn()
    raise ValueError(f"Unknown model architecture: {architecture}")
