"""Read and write recorded driving sessions."""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, TextIO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecordedFrame:
    image_path: Path
    timestamp: float
    throttle: float
    steering: float


def load_session(session_path: Path) -> list[RecordedFrame]:
    """Load a session and validate every label and referenced image."""
    frames: list[RecordedFrame] = []
    images_directory = (session_path / "images").resolve()

    with (session_path / "labels.csv").open(
        newline="",
        encoding="utf-8-sig",
    ) as labels:
        reader = csv.DictReader(labels)
        required_columns = {"image", "timestamp", "throttle", "steering"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "labels.csv requires image, timestamp, throttle and steering columns"
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                image_path = (images_directory / row["image"]).resolve()
                frame = RecordedFrame(
                    image_path=image_path,
                    timestamp=float(row["timestamp"]),
                    throttle=float(row["throttle"]),
                    steering=float(row["steering"]),
                )
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid label on CSV line {line_number}") from error

            if not image_path.is_relative_to(images_directory):
                raise ValueError(
                    f"Image on CSV line {line_number} is outside the images directory"
                )
            if not image_path.is_file():
                raise ValueError(f"Missing image: {image_path}")
            if not all(
                math.isfinite(value)
                for value in (frame.timestamp, frame.throttle, frame.steering)
            ):
                raise ValueError(f"Non-finite number on CSV line {line_number}")
            if frames and frame.timestamp < frames[-1].timestamp:
                raise ValueError(f"Timestamp goes backwards on CSV line {line_number}")
            frames.append(frame)

    if not frames:
        raise ValueError("The session contains no frames")
    return frames


class DatasetWriter:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._session_directory: Path | None = None
        self._images_directory: Path | None = None
        self._labels_file: TextIO | None = None
        self._labels_writer: Any = None
        self._recorded_frame_count = 0

    def start(self) -> None:
        if self.is_active:
            raise RuntimeError("A dataset session is already active")

        self._root.mkdir(parents=True, exist_ok=True)
        session_number = self._next_session_number()
        session_directory = self._root / f"session_{session_number:03d}"
        images_directory = session_directory / "images"
        images_directory.mkdir(parents=True)

        labels_file = (session_directory / "labels.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        )
        try:
            labels_writer = csv.writer(labels_file)
            labels_writer.writerow(
                ["frame", "image", "timestamp", "throttle", "steering"]
            )
        except Exception:
            labels_file.close()
            raise

        self._session_directory = session_directory
        self._images_directory = images_directory
        self._labels_file = labels_file
        self._labels_writer = labels_writer
        self._recorded_frame_count = 0
        logger.info("Dataset session created at %s", session_directory)

    def stop(self) -> None:
        if self._session_directory is None:
            return

        session_directory = self._session_directory
        try:
            if self._labels_file is not None:
                self._labels_file.close()

            metadata = {
                "resolution": "QVGA (320x240)",
                "fps": "variable (every received frame)",
                "camera": "ESP32-S3 OV3660",
                "driver": "DRV8833 (H-Bridge) + MG90S Servo",
                "date": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
                "session_path": str(session_directory),
                "total_frames": self._recorded_frame_count,
            }
            (session_directory / "metadata.json").write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )
            logger.info("Dataset closed - %d frames", self._recorded_frame_count)
        finally:
            self._labels_file = None
            self._labels_writer = None
            self._images_directory = None
            self._session_directory = None

    def write(
        self,
        jpeg_bytes: bytes,
        throttle: float,
        steering: float,
        timestamp: float | None = None,
    ) -> bool:
        """Write one complete sample and keep the image and label consistent."""
        if self._images_directory is None or self._labels_writer is None:
            return False

        if timestamp is None:
            timestamp = time.monotonic()

        frame_number = self._recorded_frame_count + 1
        image_name = f"{frame_number:06d}.jpg"
        image_path = self._images_directory / image_name
        try:
            image_path.write_bytes(jpeg_bytes)
        except OSError as error:
            logger.error("Failed to write image %s: %s", image_name, error)
            return False

        try:
            self._labels_writer.writerow(
                [
                    frame_number,
                    image_name,
                    f"{timestamp:.06f}",
                    f"{throttle}",
                    f"{steering}",
                ]
            )
        except (OSError, csv.Error) as error:
            logger.error("Failed to write label for %s: %s", image_name, error)
            try:
                image_path.unlink()
            except OSError as cleanup_error:
                logger.error(
                    "Failed to remove orphan image %s: %s",
                    image_name,
                    cleanup_error,
                )
            return False

        self._recorded_frame_count += 1
        return True

    def _next_session_number(self) -> int:
        session_number = 1
        while (self._root / f"session_{session_number:03d}").exists():
            session_number += 1
        return session_number

    @property
    def frame_count(self) -> int:
        return self._recorded_frame_count

    @property
    def is_active(self) -> bool:
        return self._session_directory is not None

    @property
    def current_session_name(self) -> str:
        if self._session_directory is None:
            return ""
        return self._session_directory.name
