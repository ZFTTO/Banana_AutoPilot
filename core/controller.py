"""Keyboard and game-controller input."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
from typing import Literal, Sequence

import pygame

from configs.settings import ControllerConfig
from core.command import DriveCommand

logger = logging.getLogger(__name__)

ControllerAction = Literal["toggle_recording", "toggle_drive_mode", "exit"]


@dataclass
class ControllerState:
    command: DriveCommand = field(default_factory=DriveCommand)
    action: ControllerAction | None = None


class Controller(ABC):
    @abstractmethod
    def start(self) -> None:
        """Start the controller's input loop."""
        ...

    @abstractmethod
    def stop(self) -> None:
        """Stop the controller's input loop."""
        ...

    @abstractmethod
    def read(self) -> ControllerState:
        """Read the current driving command and button action."""
        ...


class KeyboardController(Controller):
    def __init__(self, config: ControllerConfig):
        self._config = config
        self._initialized = False

        self._prev_keycodes: Sequence[bool] | None = None
        self._kcode_up: int = 0
        self._kcode_down: int = 0
        self._kcode_left: int = 0
        self._kcode_right: int = 0
        self._kcode_record: int = 0
        self._kcode_drive_mode: int = 0
        self._kcode_exit: int = 0

    def start(self) -> None:
        if not pygame.get_init():
            pygame.init()

        # macOS:
        # pygame.key.get_pressed() may not work unless SDL has an active display.
        # Create a minimal hidden window when no display exists.
        if pygame.display.get_surface() is None:
            pygame.display.set_mode((1, 1))

        try:
            self._kcode_up = pygame.key.key_code(self._config.keyboard.throttle_up)
            self._kcode_down = pygame.key.key_code(self._config.keyboard.throttle_down)
            self._kcode_left = pygame.key.key_code(self._config.keyboard.steer_left)
            self._kcode_right = pygame.key.key_code(self._config.keyboard.steer_right)
            self._kcode_record = pygame.key.key_code(self._config.keyboard.toggle_recording)
            self._kcode_drive_mode = pygame.key.key_code(
                self._config.keyboard.toggle_drive_mode
            )
            self._kcode_exit = pygame.key.key_code(self._config.keyboard.exit)
        except ValueError as exc:
            raise ValueError(f"Invalid keyboard configuration: {exc}") from exc

        self._initialized = True
        logger.info("Keyboard controller initialized.")

    def stop(self) -> None:
        if self._initialized:
            self._initialized = False
            logger.info("Keyboard controller stopped.")

    def read(self) -> ControllerState:
        if not self._initialized:
            return ControllerState()

        if pygame.event.get(pygame.QUIT):
            return ControllerState(action="exit")

        pygame.event.pump()
        curr_keycodes = pygame.key.get_pressed()

        if self._prev_keycodes is None:
            self._prev_keycodes = curr_keycodes

        state = ControllerState()

        if curr_keycodes[self._kcode_up]:
            state.command.throttle = 1.0
        elif curr_keycodes[self._kcode_down]:
            state.command.throttle = -1.0
        if curr_keycodes[self._kcode_left]:
            state.command.steering = -1.0
        elif curr_keycodes[self._kcode_right]:
            state.command.steering = 1.0

        if (
            curr_keycodes[self._kcode_record]
            and not self._prev_keycodes[self._kcode_record]
        ):
            state.action = "toggle_recording"
        elif (
            curr_keycodes[self._kcode_drive_mode]
            and not self._prev_keycodes[self._kcode_drive_mode]
        ):
            state.action = "toggle_drive_mode"
        elif (
            curr_keycodes[self._kcode_exit]
            and not self._prev_keycodes[self._kcode_exit]
        ):
            state.action = "exit"

        self._prev_keycodes = curr_keycodes
        return state


class SwitchController(Controller):
    def __init__(self, config: ControllerConfig):
        self._config = config
        self._initialized = False

        self._joystick: pygame.joystick.Joystick | None = None
        self._prev_btn_rec: bool = False
        self._prev_btn_drive_mode: bool = False
        self._prev_btn_ext: bool = False

    def start(self) -> None:
        if self._initialized:
            return
        if not pygame.joystick.get_init():
            pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            return

        try:
            self._joystick = pygame.joystick.Joystick(0)
            self._joystick.init()
            self._initialized = True
            logger.info("Switch controller initialized.")

        except Exception as exc:
            logger.error("Switch controller initialization failed: %s", exc)

    def stop(self) -> None:
        if self._joystick is not None:
            self._joystick.quit()

        self._initialized = False
        logger.info("Switch controller stopped.")

    def read(self) -> ControllerState:
        if not self._initialized or self._joystick is None:
            return ControllerState()

        if pygame.event.get(pygame.QUIT):
            return ControllerState(action="exit")

        pygame.event.pump()
        state = ControllerState()

        try:
            raw_throttle = -self._joystick.get_axis(self._config.switch.throttle_axis)
            raw_steering = self._joystick.get_axis(self._config.switch.steering_axis)

            state.command.throttle = (
                0.0
                if abs(raw_throttle) < self._config.switch.deadzone
                else raw_throttle
            )
            state.command.steering = (
                0.0
                if abs(raw_steering) < self._config.switch.deadzone
                else raw_steering
            )

            curr_btn_rec = self._joystick.get_button(
                self._config.switch.toggle_recording_button
            )
            drive_mode_button = self._config.switch.toggle_drive_mode_button
            curr_btn_drive_mode = (
                self._joystick.get_button(drive_mode_button)
                if drive_mode_button < self._joystick.get_numbuttons()
                else False
            )
            curr_btn_ext = self._joystick.get_button(self._config.switch.exit_button)

            if curr_btn_rec and not self._prev_btn_rec:
                state.action = "toggle_recording"
            if curr_btn_drive_mode and not self._prev_btn_drive_mode:
                state.action = "toggle_drive_mode"
            if curr_btn_ext and not self._prev_btn_ext:
                state.action = "exit"

            self._prev_btn_rec = curr_btn_rec
            self._prev_btn_drive_mode = curr_btn_drive_mode
            self._prev_btn_ext = curr_btn_ext

        except Exception as exc:
            logger.error("Joystick reading error: %s", exc)
            self._initialized = False

        return state

    @property
    def available(self) -> bool:
        return self._initialized


def create_controller(config: ControllerConfig) -> Controller:
    if config.mode == "switch":
        return SwitchController(config)
    return KeyboardController(config)
