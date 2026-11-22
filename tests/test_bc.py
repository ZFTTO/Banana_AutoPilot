import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from bc.artifact import ModelMetadata, load_artifact, save_artifact
from bc.data import (
    DrivingDataset,
    PreprocessingConfig,
    command_statistics,
    discover_sessions,
    preprocess_frame,
    split_sessions,
    validate_command_variation,
)
from bc.evaluation import evaluate_model
from bc.model import create_model
from bc.predictor import load_predictor
from bc.training import TrainingConfig, train_model
from core.dataset import DatasetWriter


def create_session(root: Path, values: list[tuple[float, float]]) -> Path:
    writer = DatasetWriter(root)
    writer.start()
    session = root / writer.current_session_name
    image = np.full((24, 32, 3), 127, dtype=np.uint8)
    encoded, jpeg = cv2.imencode(".jpg", image)
    if not encoded:
        raise RuntimeError("Could not create test JPEG")
    for index, (throttle, steering) in enumerate(values):
        writer.write(
            jpeg.tobytes(),
            throttle,
            steering,
            timestamp=float(index),
        )
    writer.stop()
    return session


class DataTests(unittest.TestCase):
    def test_shared_preprocessing_returns_chw_tensor(self):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        config = PreprocessingConfig(width=64, height=48)

        tensor = preprocess_frame(frame, config)

        self.assertEqual(tensor.shape, (3, 48, 64))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_sessions_are_split_without_crossing_session_boundaries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            create_session(root, [(0.1, -0.1), (0.2, -0.2)])
            create_session(root, [(0.3, -0.3), (0.4, -0.4)])

            sessions = discover_sessions(root)
            split = split_sessions(sessions, validation_ratio=0.5, seed=1)
            training_parents = {
                frame.image_path.parent.parent for frame in split.train_frames
            }
            validation_parents = {
                frame.image_path.parent.parent
                for frame in split.validation_frames
            }

            self.assertEqual(len(sessions), 2)
            self.assertTrue(training_parents.isdisjoint(validation_parents))

    def test_dataset_returns_image_and_two_driving_values(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = create_session(root, [(0.25, -0.5)])
            frames = split_sessions([session], seed=1).train_frames

            image, target = DrivingDataset(frames)[0]

            self.assertEqual(image.shape, (3, 240, 320))
            torch.testing.assert_close(target, torch.tensor([0.25, -0.5]))

    def test_identical_commands_are_rejected_for_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = create_session(root, [(0.0, 0.0), (0.0, 0.0)])
            frames = split_sessions([session], seed=1).train_frames

            with self.assertRaisesRegex(ValueError, "identical"):
                validate_command_variation(frames)

            self.assertEqual(command_statistics(frames)["unique_commands"], 1)


class ArtifactTests(unittest.TestCase):
    def test_artifact_round_trip_and_predictor_interface(self):
        with TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "banana_bc_v1"
            model = create_model()
            metadata = ModelMetadata(training={"epochs": 1})

            save_artifact(model, artifact_path, metadata, {"loss": 0.5})
            artifact = load_artifact(artifact_path)
            predictor = load_predictor(artifact_path, device="cpu")
            command = predictor.predict(
                np.zeros((240, 320, 3), dtype=np.uint8)
            )

            self.assertEqual(artifact.metadata.name, "banana_bc_v1")
            self.assertEqual(artifact.metrics["loss"], 0.5)
            self.assertGreaterEqual(command.throttle, -1.0)
            self.assertLessEqual(command.throttle, 1.0)
            self.assertGreaterEqual(command.steering, -1.0)
            self.assertLessEqual(command.steering, 1.0)
            metadata_json = json.loads(
                (artifact_path / "metadata.json").read_text()
            )
            self.assertEqual(metadata_json["outputs"], ["throttle", "steering"])


class EvaluationTests(unittest.TestCase):
    def test_evaluation_uses_explicit_test_dataset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_path = root / "models" / "banana_bc_v1"
            test_dataset = root / "test"
            create_session(test_dataset, [(0.2, -0.1), (0.4, 0.3)])
            save_artifact(create_model(), artifact_path, ModelMetadata())

            metrics = evaluate_model(
                artifact_path,
                test_dataset,
                device="cpu",
                batch_size=2,
            )

            self.assertEqual(metrics["test_frames"], 2)
            self.assertTrue(
                (artifact_path / "plots" / "throttle_comparison.png").is_file()
            )
            saved_metrics = json.loads(
                (artifact_path / "metrics.json").read_text()
            )
            self.assertEqual(saved_metrics["evaluation"]["test_frames"], 2)


class TrainingTests(unittest.TestCase):
    def test_one_epoch_creates_a_complete_artifact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_directory = root / "datasets"
            artifact_directory = root / "models" / "smoke"
            create_session(
                dataset_directory,
                [(0.0, 0.0), (0.4, -0.5), (0.6, 0.5), (0.2, 0.1)],
            )

            result = train_model(
                TrainingConfig(
                    dataset_directory=dataset_directory,
                    output_directory=artifact_directory,
                    model_name="smoke",
                    epochs=1,
                    batch_size=2,
                    device="cpu",
                    preprocessing=PreprocessingConfig(width=192, height=144),
                )
            )

            self.assertEqual(result.artifact_directory, artifact_directory)
            self.assertTrue((artifact_directory / "model.pt").is_file())
            self.assertTrue((artifact_directory / "metadata.json").is_file())
            self.assertTrue((artifact_directory / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
