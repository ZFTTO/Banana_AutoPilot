"""Neural-network architectures used by behavior cloning."""

from __future__ import annotations

import torch
from torch import nn


DEFAULT_ARCHITECTURE = "banana_cnn"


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

class MyModel(nn.Module):
    """Small example CNN that predicts throttle and steering."""
    """You can replace this with your own architecture for experimentation."""
    """the model needs to match the training model architecture in colab."""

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

def create_model(architecture: str = DEFAULT_ARCHITECTURE) -> nn.Module:
    if architecture == "banana_cnn":
        return BananaCnn()
    if architecture == "my_model":
        return MyModel()
    raise ValueError(f"Unknown model architecture: {architecture}")
