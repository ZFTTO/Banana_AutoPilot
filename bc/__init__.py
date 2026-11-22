"""Shared behavior-cloning training and inference interfaces."""

from bc.artifact import ModelMetadata, load_artifact, save_artifact
from bc.predictor import Predictor, load_predictor

__all__ = [
    "ModelMetadata",
    "Predictor",
    "load_artifact",
    "load_predictor",
    "save_artifact",
]
