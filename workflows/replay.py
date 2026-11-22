"""Replay a recorded session locally without connecting to the vehicle."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import math
from pathlib import Path

import cv2

from configs import AppConfig
from core.command import DriveCommand
from core.dataset import RecordedFrame, load_session
from core.display import Display, DisplayState


def _configure_replay_events() -> None:
    """Keep controller events out of Replay's keyboard-only event queue."""
    import pygame

    pygame.event.set_blocked(None)
    pygame.event.set_allowed((pygame.QUIT, pygame.KEYDOWN))
    pygame.event.clear()


def replay(session_path: Path, frames: list[RecordedFrame], speed: float) -> None:
    """Play a session; arrow keys step through frames while paused."""
    import pygame

    pygame.init()
    display = Display(
        f"Banana AutoPilot Replay - {session_path.name}",
        AppConfig().display,
    )
    try:
        display.start()
        _configure_replay_events()
        clock = pygame.time.Clock()
        timestamps = [frame.timestamp - frames[0].timestamp for frame in frames]
        duration = timestamps[-1]
        playhead = 0.0
        frame_index = 0
        loaded_index = -1
        loaded_frame = None
        paused = False
        running = True

        while running:
            elapsed = clock.tick(60) / 1000.0
            if not paused:
                playhead = min(duration, playhead + elapsed * speed)
                frame_index = max(0, bisect_right(timestamps, playhead) - 1)
                if playhead >= duration:
                    paused = True

            for event in pygame.event.get((pygame.QUIT, pygame.KEYDOWN)):
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        if paused and frame_index == len(frames) - 1:
                            frame_index = 0
                            playhead = 0.0
                        paused = not paused
                    elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        paused = True
                        step = -1 if event.key == pygame.K_LEFT else 1
                        frame_index = max(
                            0,
                            min(len(frames) - 1, frame_index + step),
                        )
                        playhead = timestamps[frame_index]
                    elif event.key == pygame.K_HOME:
                        frame_index = 0
                        playhead = 0.0
                    elif event.key == pygame.K_UP:
                        speed = min(8.0, speed * 2)
                    elif event.key == pygame.K_DOWN:
                        speed = max(0.125, speed / 2)

            if not running:
                break

            frame = frames[frame_index]
            if frame_index != loaded_index:
                loaded_frame = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
                if loaded_frame is None:
                    raise ValueError(f"Cannot decode image: {frame.image_path}")
                loaded_index = frame_index

            if loaded_frame is None:
                raise ValueError(f"Cannot decode image: {frame.image_path}")

            status = "PAUSED" if paused else "PLAYING"
            display_state = DisplayState(
                mode="REPLAY",
                status=status,
                command=DriveCommand(
                    throttle=frame.throttle,
                    steering=frame.steering,
                ),
                session=session_path.name,
                metrics=(
                    f"Frame {frame_index + 1}/{len(frames)}",
                    f"{playhead:.2f}s / {duration:.2f}s",
                    f"Speed {speed:g}x",
                ),
                hint=(
                    "Space pause · L/R step · U/D speed · Q quit"
                ),
            )
            display.show(loaded_frame, display_state)
    finally:
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay recorded images and driving labels locally."
    )
    parser.add_argument(
        "--session",
        type=Path,
        required=True,
        help="Session directory containing labels.csv and images/",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback multiplier from 0.125 to 8 (default: 1)",
    )
    args = parser.parse_args()

    if not math.isfinite(args.speed) or not 0.125 <= args.speed <= 8:
        parser.error("--speed must be between 0.125 and 8")

    try:
        frames = load_session(args.session)
        replay(args.session, frames, args.speed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Replay error: {error}\n")


if __name__ == "__main__":
    main()
