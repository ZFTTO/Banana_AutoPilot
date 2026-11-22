"""Drive the vehicle manually and record camera samples."""

from __future__ import annotations

import argparse
import logging
from time import monotonic
from typing import Callable

import numpy as np
import pygame

from configs import AppConfig
from core.camera import CameraFrame, CameraStream, jpeg_to_cv_mat
from core.controller import Controller, create_controller
from core.dataset import DatasetWriter
from core.display import Display, DisplayState
from core.vehicle import VehicleClient

logger = logging.getLogger(__name__)


def camera_status(
    camera: CameraStream,
    last_frame_received_at: float | None,
    stale_after: float,
) -> str:
    """Describe whether the displayed camera image is current."""
    if not camera.is_connected:
        return "OFFLINE"
    if last_frame_received_at is None:
        return "WAITING"
    if monotonic() - last_frame_received_at > stale_after:
        return "STALE"
    return "LIVE"


def frame_matches_command(
    frame: CameraFrame,
    command_sampled_at: float,
    maximum_age: float,
) -> bool:
    """Return whether a camera frame is recent enough for this command."""
    age = monotonic() - frame.received_at
    arrived_after_command = frame.received_at >= command_sampled_at
    is_recent = 0.0 <= age <= maximum_age
    return arrived_after_command and is_recent


def run_cleanup(name: str, action: Callable[[], object]) -> None:
    """Run one cleanup action without preventing the remaining actions."""
    try:
        action()
    except Exception:
        logger.exception("Failed to stop %s", name)


class RecordingWorkflow:
    """Coordinate controller input, vehicle commands, camera, and dataset output."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        recording = self.config.recording
        runtime = self.config.runtime

        self.controller: Controller = create_controller(self.config.controller)
        self.camera = CameraStream(
            stream_url=self.config.esp32.camera_url,
            queue_maxsize=runtime.camera_queue_size,
            reconnect_interval=runtime.camera_reconnect_interval,
        )
        self.vehicle = VehicleClient(
            ws_url=self.config.esp32.websocket_url,
            send_interval=runtime.websocket_send_interval,
        )
        self.dataset = DatasetWriter(recording.dataset_directory)
        self.display = Display(recording.window_name, self.config.display)

        self.last_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.last_frame_received_at: float | None = None

    def run(self) -> None:
        """Start all components and process input until the user exits."""
        pygame.init()
        try:
            self.display.start()
            self.controller.start()
            self.camera.start()
            self.vehicle.start()
            logger.info("Recording workflow started")

            while self.process_once():
                pass
        finally:
            self.stop()

    def process_once(self) -> bool:
        """Process one controller command and one possible camera frame."""
        state = self.controller.read()
        command_sampled_at = monotonic()

        if state.action == "exit":
            return False
        if state.action == "toggle_recording":
            self.toggle_recording()

        self.vehicle.send_command(state.command)

        camera_frame = self.camera.get_latest_frame(timeout=0.2)
        decoded_frame = (
            jpeg_to_cv_mat(camera_frame.jpeg_bytes)
            if camera_frame is not None
            else None
        )

        if decoded_frame is not None and camera_frame is not None:
            self.last_frame = decoded_frame
            self.last_frame_received_at = camera_frame.received_at

            if self.dataset.is_active and frame_matches_command(
                camera_frame,
                command_sampled_at,
                self.config.recording.maximum_frame_age,
            ):
                self.dataset.write(
                    jpeg_bytes=camera_frame.jpeg_bytes,
                    throttle=state.command.throttle,
                    steering=state.command.steering,
                    timestamp=camera_frame.received_at,
                )

        display_state = DisplayState(
            mode="COLLECT",
            status="RECORDING" if self.dataset.is_active else "IDLE",
            command=state.command,
            camera_status=camera_status(
                self.camera,
                self.last_frame_received_at,
                self.config.runtime.camera_stale_after,
            ),
            session=self.dataset.current_session_name,
            metrics=(f"{self.dataset.frame_count} frames",),
            hint="R start/stop recording · Q quit",
        )
        self.display.show(self.last_frame, display_state)
        return True

    def toggle_recording(self) -> None:
        if self.dataset.is_active:
            self.dataset.stop()
            logger.info("Recording stopped")
        else:
            self.dataset.start()
            logger.info("Recording started")

    def stop(self) -> None:
        """Stop the car first, then close every component independently."""
        try:
            sent = self.vehicle.send_stop_and_wait(
                timeout=self.config.runtime.stop_command_timeout
            )
            if not sent:
                logger.warning("Could not confirm that the stop command was sent")
        except Exception:
            logger.exception("Failed to send the stop command")

        for name, action in (
            ("dataset writer", self.dataset.stop),
            ("controller", self.controller.stop),
            ("camera", self.camera.stop),
            ("vehicle connection", self.vehicle.stop),
            ("pygame", pygame.quit),
        ):
            run_cleanup(name, action)

        logger.info("Recording workflow stopped")


def main() -> None:
    config = AppConfig()
    parser = argparse.ArgumentParser(
        description="Drive manually and record camera samples."
    )
    parser.add_argument(
        "--controller",
        choices=("keyboard", "switch"),
        default=config.controller.mode,
        help="Input device for this run (default: %(default)s)",
    )
    args = parser.parse_args()

    config.controller.mode = args.controller
    RecordingWorkflow(config).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
