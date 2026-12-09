"""Start or stop behavior-cloning control in the shared driving GUI."""

from __future__ import annotations

import argparse
from enum import Enum
import logging
from pathlib import Path
from time import monotonic, perf_counter
from typing import Callable

import numpy as np
import pygame

from bc.predictor import Predictor, load_predictor
from configs import AppConfig
from core.camera import CameraStream, jpeg_to_cv_mat
from core.command import DriveCommand
from core.display import Display, DisplayState
from core.vehicle import VehicleClient

logger = logging.getLogger(__name__)


class DriveMode(Enum):
    STOPPED = "STOPPED"
    AUTODRIVE = "AUTODRIVE"

    def toggled(self) -> DriveMode:
        return (
            DriveMode.AUTODRIVE
            if self is DriveMode.STOPPED
            else DriveMode.STOPPED
        )


def _run_cleanup(name: str, action: Callable[[], object]) -> None:
    try:
        action()
    except Exception:
        logger.exception("Failed to stop %s", name)


class AutonomousDrivingWorkflow:
    """Coordinate model inference, vehicle commands, and the shared display."""

    def __init__(
        self,
        config: AppConfig | None = None,
        model_directory: str | Path | None = None,
        device: str | None = None,
        predictor: Predictor | None = None,
    ) -> None:
        self.config = config or AppConfig()
        runtime = self.config.runtime
        inference = self.config.inference

        self.camera = CameraStream(
            stream_url=self.config.esp32.camera_url,
            queue_maxsize=runtime.camera_queue_size,
            reconnect_interval=runtime.camera_reconnect_interval,
        )
        self.vehicle = VehicleClient(
            ws_url=self.config.esp32.websocket_url,
            send_interval=runtime.websocket_send_interval,
        )
        self.display = Display(inference.window_name, self.config.display)
        self.predictor = predictor or load_predictor(
            model_directory or inference.model_directory,
            device or inference.device,
        )

        self.mode = DriveMode.STOPPED
        self.last_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.last_frame_received_at: float | None = None
        self.auto_command = DriveCommand()
        self.inference_milliseconds: float | None = None

    def run(self) -> None:
        pygame.init()
        try:
            self.display.start()
            self.camera.start()
            self.vehicle.start()
            logger.info("Autonomous driving workflow started in Stopped mode")

            while self.process_once():
                pass
        finally:
            self.stop()

    def process_once(self) -> bool:
        if not self._process_input():
            return False

        camera_frame = self.camera.get_latest_frame(
            timeout=0.2 if self.mode is DriveMode.AUTODRIVE else 0.05
        )
        decoded_frame = (
            jpeg_to_cv_mat(camera_frame.jpeg_bytes)
            if camera_frame is not None
            else None
        )
        if decoded_frame is not None and camera_frame is not None:
            self.last_frame = decoded_frame
            self.last_frame_received_at = camera_frame.received_at
            if self.mode is DriveMode.AUTODRIVE:
                try:
                    started_at = perf_counter()
                    self.auto_command = self.predictor.predict(decoded_frame)
                    self.inference_milliseconds = (
                        perf_counter() - started_at
                    ) * 1000.0
                except Exception:
                    logger.exception("Autodrive inference failed; stopping vehicle")
                    self._stop_autodrive()

        camera_state = self._camera_status()
        if self.mode is DriveMode.AUTODRIVE and camera_state != "LIVE":
            logger.warning("Camera is %s; stopping autodrive", camera_state)
            self._stop_autodrive()

        command = (
            self.auto_command
            if self.mode is DriveMode.AUTODRIVE
            else DriveCommand()
        )
        self.vehicle.send_command(command)

        inference_text = (
            f"Inference {self.inference_milliseconds:.1f} ms"
            if self.inference_milliseconds is not None
            else "Inference --"
        )
        display_state = DisplayState(
            mode="DRIVE",
            status=self.mode.value,
            command=command,
            camera_status=camera_state,
            metrics=(
                f"Model {self.predictor.model_name}",
                f"Device {self.predictor.device_name}",
                inference_text,
            ),
            hint="SPACE autodrive/stop · Q quit",
        )
        self.display.show(self.last_frame, display_state)
        return True

    def _process_input(self) -> bool:
        for event in pygame.event.get((pygame.QUIT, pygame.KEYDOWN)):
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_q
            ):
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                self.mode = self.mode.toggled()
                self.auto_command = DriveCommand()
                self.inference_milliseconds = None
                if self.mode is DriveMode.STOPPED:
                    self.vehicle.send_command(DriveCommand())
                logger.info("Drive mode changed to %s", self.mode.value)
        return True

    def _stop_autodrive(self) -> None:
        self.mode = DriveMode.STOPPED
        self.auto_command = DriveCommand()
        self.inference_milliseconds = None

    def _camera_status(self) -> str:
        if not self.camera.is_connected:
            return "OFFLINE"
        if self.last_frame_received_at is None:
            return "WAITING"
        stale_after = self.config.runtime.camera_stale_after
        if monotonic() - self.last_frame_received_at > stale_after:
            return "STALE"
        return "LIVE"

    def stop(self) -> None:
        try:
            sent = self.vehicle.send_stop_and_wait(
                timeout=self.config.runtime.stop_command_timeout
            )
            if not sent:
                logger.warning("Could not confirm that the stop command was sent")
        except Exception:
            logger.exception("Failed to send the stop command")

        for name, action in (
            ("camera", self.camera.stop),
            ("vehicle connection", self.vehicle.stop),
            ("pygame", pygame.quit),
        ):
            _run_cleanup(name, action)


def main() -> None:
    defaults = AppConfig().inference
    parser = argparse.ArgumentParser(
        description="Start or stop behavior-cloning driving from the keyboard."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(defaults.model_directory),
        help="Model artifact directory containing model.pt and metadata.json",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default=defaults.device,
    )
    args = parser.parse_args()

    try:
        AutonomousDrivingWorkflow(
            model_directory=args.model,
            device=args.device,
        ).run()
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Autonomous driving error: {error}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
