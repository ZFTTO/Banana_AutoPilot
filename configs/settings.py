"""Application settings for recording, replay, and vehicle control."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Esp32Config:
    host: str = "192.168.4.1"
    camera_port: int = 81
    camera_path: str = "/stream"
    websocket_port: int = 80
    websocket_path: str = "/ws"

    @property
    def camera_url(self) -> str:
        return f"http://{self.host}:{self.camera_port}{self.camera_path}"

    @property
    def websocket_url(self) -> str:
        return f"ws://{self.host}:{self.websocket_port}{self.websocket_path}"


@dataclass
class KeyboardConfig:
    throttle_up: str = "w"
    throttle_down: str = "s"
    steer_left: str = "a"
    steer_right: str = "d"
    toggle_recording: str = "r"
    toggle_drive_mode: str = "m"
    exit: str = "q"


@dataclass
class SwitchConfig:
    deadzone: float = 0.05
    throttle_axis: int = 1
    steering_axis: int = 2
    toggle_recording_button: int = 1
    toggle_drive_mode_button: int = 2
    exit_button: int = 0


@dataclass
class ControllerConfig:
    mode: Literal["keyboard", "switch"] = "keyboard"
    keyboard: KeyboardConfig = field(default_factory=KeyboardConfig)
    switch: SwitchConfig = field(default_factory=SwitchConfig)


@dataclass
class RuntimeConfig:
    """Connection and camera timing shared by live workflows."""

    websocket_send_interval: float = 0.025
    stop_command_timeout: float = 1.0
    camera_queue_size: int = 8
    camera_reconnect_interval: float = 2.0
    camera_stale_after: float = 0.5


@dataclass
class RecordingConfig:
    dataset_directory: str = "datasets"
    maximum_frame_age: float = 0.15
    window_name: str = "Banana AutoPilot"


@dataclass
class InferenceConfig:
    model_directory: str = "models/banana_bc_v1"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    window_name: str = "Banana AutoPilot"


@dataclass
class DisplayConfig:
    image_width: int = 720
    image_height: int = 540
    throttle_bar_width: int = 94
    steering_hud_width: int = 520
    steering_hud_height: int = 82
    information_height: int = 82

    @property
    def window_width(self) -> int:
        return self.image_width + self.throttle_bar_width

    @property
    def window_height(self) -> int:
        return self.image_height + self.information_height


@dataclass
class AppConfig:
    esp32: Esp32Config = field(default_factory=Esp32Config)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
