"""Shared Pygame display for recording, replay, and autonomous driving."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pygame

from configs import DisplayConfig
from core.command import DriveCommand


@dataclass(frozen=True)
class DisplayState:
    mode: str
    status: str
    command: DriveCommand
    camera_status: str = ""
    session: str = ""
    metrics: tuple[str, ...] = ()
    hint: str = ""
    show_drive_mode_toggle: bool = False


class Display:
    """Render a scaled image, command bars, status, and workflow hints."""

    _BACKGROUND = (244, 247, 250)
    _PANEL = (252, 253, 254)
    _TRACK = (203, 211, 221)
    _TEXT = (28, 37, 49)
    _MUTED_TEXT = (102, 114, 133)
    _HUD_TRACK = (78, 89, 104)
    _HUD_TEXT = (245, 248, 252)
    _HUD_MUTED_TEXT = (184, 194, 207)
    _DARK_BADGE = (18, 23, 31)
    _POSITIVE = (46, 204, 113)
    _NEGATIVE = (231, 76, 60)
    _COMMAND = (52, 152, 219)
    _WARNING = (241, 196, 15)

    def __init__(
        self,
        window_name: str = "Banana AutoPilot",
        config: DisplayConfig | None = None,
    ) -> None:
        self._window_name = window_name
        self._config = config or DisplayConfig()
        self._screen: pygame.Surface | None = None
        self._font: pygame.font.Font | None = None
        self._small_font: pygame.font.Font | None = None
        self._cached_frame: np.ndarray | None = None
        self._cached_frame_surface: pygame.Surface | None = None
        self._drive_mode_button = pygame.Rect(
            self._config.image_width // 2 - 92,
            12,
            184,
            30,
        )

    def start(self) -> None:
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self._screen = pygame.display.set_mode(
            (self._config.window_width, self._config.window_height)
        )
        pygame.display.set_caption(self._window_name)
        self._font = pygame.font.Font(None, 25)
        self._small_font = pygame.font.Font(None, 20)

    def show(self, frame: np.ndarray, state: DisplayState) -> None:
        """Render one workflow state without modifying the source frame."""
        if self._screen is None or self._font is None or self._small_font is None:
            raise RuntimeError("Display.start() must be called before show()")

        self._screen.fill(self._BACKGROUND)
        self._screen.blit(self._frame_surface(frame), (0, 0))
        self._draw_image_badges(state)
        if state.show_drive_mode_toggle:
            self._draw_drive_mode_toggle(state.status)
        self._draw_throttle_bar(state.command.throttle)
        self._draw_steering_hud(state.command.steering)
        self._draw_information(state)
        pygame.display.flip()

    def drive_mode_toggle_clicked(self) -> bool:
        """Return whether the shared Manual/Auto control was clicked."""
        for event in pygame.event.get(pygame.MOUSEBUTTONUP):
            if event.button == 1 and self._drive_mode_button.collidepoint(event.pos):
                return True
        return False

    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize a BGR image to the configured 4:3 display area."""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Display frame must be a BGR image with three channels")

        target_size = (self._config.image_width, self._config.image_height)
        is_upscaling = (
            target_size[0] > frame.shape[1]
            or target_size[1] > frame.shape[0]
        )
        interpolation = cv2.INTER_LINEAR if is_upscaling else cv2.INTER_AREA
        return cv2.resize(frame, target_size, interpolation=interpolation)

    def _frame_surface(self, frame: np.ndarray) -> pygame.Surface:
        if self._cached_frame is frame and self._cached_frame_surface is not None:
            return self._cached_frame_surface

        resized_frame = self.resize_frame(frame)
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        surface = pygame.surfarray.make_surface(rgb_frame.swapaxes(0, 1))
        self._cached_frame = frame
        self._cached_frame_surface = surface
        return surface

    def _draw_image_badges(self, state: DisplayState) -> None:
        mode_text = f"{state.mode}  |  {state.status}"
        self._draw_badge(mode_text, 12, 12, self._status_color(state.status))

        if state.session:
            self._draw_badge(
                state.session,
                12,
                44,
                self._DARK_BADGE,
                self._HUD_TEXT,
            )

        if state.camera_status:
            text_surface = self._small_font.render(
                state.camera_status,
                True,
                self._TEXT,
            )
            badge_width = text_surface.get_width() + 20
            badge_x = self._config.image_width - badge_width - 12
            badge_color = (
                self._POSITIVE
                if state.camera_status == "LIVE"
                else self._NEGATIVE
            )
            self._draw_badge(
                state.camera_status,
                badge_x,
                12,
                badge_color,
            )

    def _draw_badge(
        self,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        text_color: tuple[int, int, int] | None = None,
    ) -> None:
        text_surface = self._small_font.render(
            text,
            True,
            text_color or self._TEXT,
        )
        badge = pygame.Rect(
            x,
            y,
            text_surface.get_width() + 20,
            text_surface.get_height() + 10,
        )
        pygame.draw.rect(self._screen, color, badge, border_radius=5)
        self._screen.blit(text_surface, (badge.x + 10, badge.y + 5))

    def _draw_drive_mode_toggle(self, active_mode: str) -> None:
        """Draw the optional segmented Manual/Auto control."""
        button = self._drive_mode_button
        manual = pygame.Rect(button.x, button.y, button.width // 2, button.height)
        auto = pygame.Rect(manual.right, button.y, button.width - manual.width, button.height)
        is_auto = active_mode.upper() == "AUTO"

        pygame.draw.rect(self._screen, self._DARK_BADGE, button, border_radius=7)
        active = auto if is_auto else manual
        active_color = self._POSITIVE if is_auto else self._COMMAND
        pygame.draw.rect(self._screen, active_color, active, border_radius=7)

        for label, segment in (("MANUAL", manual), ("AUTO", auto)):
            text = self._small_font.render(label, True, self._HUD_TEXT)
            self._screen.blit(
                text,
                (
                    segment.centerx - text.get_width() // 2,
                    segment.centery - text.get_height() // 2,
                ),
            )

    def _draw_throttle_bar(self, throttle: float) -> None:
        value = self._clamp(throttle)
        panel = pygame.Rect(
            self._config.image_width,
            0,
            self._config.throttle_bar_width,
            self._config.image_height,
        )
        pygame.draw.rect(self._screen, self._PANEL, panel)

        title = self._small_font.render("THROTTLE", True, self._TEXT)
        self._screen.blit(
            title,
            (panel.centerx - title.get_width() // 2, 14),
        )
        self._draw_centered_small(f"{value:+.2f}", panel.centerx, 38)

        track = pygame.Rect(panel.centerx - 10, 90, 20, panel.height - 180)
        pygame.draw.rect(self._screen, self._TRACK, track, border_radius=7)
        zero_y = track.centery
        marker_y = zero_y - round(value * track.height / 2)
        marker_y = max(track.top, min(track.bottom, marker_y))

        fill_top = min(zero_y, marker_y)
        fill_height = max(2, abs(zero_y - marker_y))
        fill = pygame.Rect(track.x, fill_top, track.width, fill_height)
        pygame.draw.rect(self._screen, self._COMMAND, fill, border_radius=7)
        pygame.draw.line(
            self._screen,
            self._TEXT,
            (track.x - 7, marker_y),
            (track.right + 7, marker_y),
            3,
        )
        pygame.draw.line(
            self._screen,
            self._MUTED_TEXT,
            (track.x - 5, zero_y),
            (track.right + 5, zero_y),
            1,
        )

        label_x = panel.x + 12
        self._draw_centered_small("+1", label_x, track.top - 8)
        self._draw_centered_small("0", label_x, zero_y - 8)
        self._draw_centered_small("-1", label_x, track.bottom - 8)

    def _draw_steering_hud(self, steering: float) -> None:
        value = self._clamp(steering)
        panel_width = min(
            self._config.steering_hud_width,
            self._config.image_width - 40,
        )
        panel = pygame.Rect(
            (self._config.image_width - panel_width) // 2,
            self._config.image_height - self._config.steering_hud_height - 18,
            panel_width,
            self._config.steering_hud_height,
        )

        translucent_panel = pygame.Surface(panel.size, pygame.SRCALPHA)
        pygame.draw.rect(
            translucent_panel,
            (18, 23, 31, 220),
            translucent_panel.get_rect(),
            border_radius=12,
        )
        self._screen.blit(translucent_panel, panel.topleft)

        title = self._small_font.render("STEERING", True, self._HUD_MUTED_TEXT)
        value_text = self._small_font.render(
            f"{value:+.2f}",
            True,
            self._HUD_TEXT,
        )
        self._screen.blit(title, (panel.x + 16, panel.y + 10))
        self._screen.blit(
            value_text,
            (panel.right - value_text.get_width() - 16, panel.y + 10),
        )

        track = pygame.Rect(panel.x + 18, panel.y + 42, panel.width - 36, 12)
        pygame.draw.rect(self._screen, self._HUD_TRACK, track, border_radius=7)
        zero_x = track.centerx
        marker_x = zero_x + round(value * track.width / 2)
        marker_x = max(track.left, min(track.right, marker_x))

        fill_left = min(zero_x, marker_x)
        fill_width = max(2, abs(zero_x - marker_x))
        fill = pygame.Rect(fill_left, track.y, fill_width, track.height)
        pygame.draw.rect(self._screen, self._COMMAND, fill, border_radius=7)
        pygame.draw.line(
            self._screen,
            self._HUD_TEXT,
            (marker_x, track.y - 5),
            (marker_x, track.bottom + 5),
            4,
        )
        pygame.draw.line(
            self._screen,
            self._HUD_MUTED_TEXT,
            (zero_x, track.y - 4),
            (zero_x, track.bottom + 4),
            1,
        )

        label_y = panel.y + 60
        self._draw_centered_small("-1", track.left, label_y, self._HUD_MUTED_TEXT)
        self._draw_centered_small("0", zero_x, label_y, self._HUD_MUTED_TEXT)
        self._draw_centered_small("+1", track.right, label_y, self._HUD_MUTED_TEXT)

    def _draw_information(self, state: DisplayState) -> None:
        panel = pygame.Rect(
            0,
            self._config.image_height,
            self._config.window_width,
            self._config.information_height,
        )
        pygame.draw.rect(self._screen, self._PANEL, panel)
        pygame.draw.line(
            self._screen,
            self._TRACK,
            (panel.left, panel.top),
            (panel.right, panel.top),
            1,
        )

        metric_x = panel.x + 18
        text_y = panel.centery - 8
        for index, metric in enumerate(state.metrics[:3]):
            color = self._TEXT if index == 0 else self._MUTED_TEXT
            text = self._small_font.render(metric, True, color)
            self._screen.blit(text, (metric_x, text_y))
            metric_x += text.get_width() + 22

        if state.hint:
            hint = self._small_font.render(state.hint, True, self._MUTED_TEXT)
            hint_x = panel.right - hint.get_width() - 18
            if hint_x > metric_x:
                self._screen.blit(hint, (hint_x, text_y))
            else:
                self._screen.blit(hint, (18, panel.bottom - 25))

    def _draw_centered_small(
        self,
        text: str,
        center_x: int,
        y: int,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        text_surface = self._small_font.render(
            text,
            True,
            color or self._MUTED_TEXT,
        )
        self._screen.blit(
            text_surface,
            (center_x - text_surface.get_width() // 2, y),
        )

    @classmethod
    def _status_color(cls, status: str) -> tuple[int, int, int]:
        normalized_status = status.upper()
        if normalized_status in {
            "RECORDING",
            "PLAYING",
            "LIVE",
            "READY",
            "AUTO",
        }:
            return cls._POSITIVE
        if normalized_status in {"FAULT", "OFFLINE", "STALE"}:
            return cls._NEGATIVE
        return cls._WARNING

    @staticmethod
    def _clamp(value: float) -> float:
        return max(-1.0, min(1.0, value))
