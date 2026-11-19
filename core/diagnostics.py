"""Windowed frame rates and stage timings for the recording workflow."""

import logging
from time import perf_counter


class RecordingDiagnostics:
    def __init__(self, enabled: bool = False, interval: float = 2.0):
        self.enabled = enabled
        self.interval = interval
        self.display_fps = 0.0
        self._started = perf_counter()
        self._previous_received = 0
        self._previous_dropped = 0
        self._loops = 0
        self._fresh_frames = 0
        self._missing_frames = 0
        self._decode_failures = 0
        self._timings = {}

    def update(self, camera, *, has_bytes: bool, has_frame: bool,
               timings: dict[str, float]) -> None:
        self._loops += 1
        self._fresh_frames += int(has_frame)
        self._missing_frames += int(not has_bytes)
        self._decode_failures += int(has_bytes and not has_frame)
        for name, seconds in timings.items():
            total, maximum = self._timings.get(name, (0.0, 0.0))
            self._timings[name] = (total + seconds, max(maximum, seconds))

        now = perf_counter()
        elapsed = now - self._started
        if elapsed < self.interval:
            return

        # Count newly decoded images displayed, not redraws of a cached image.
        self.display_fps = self._fresh_frames / elapsed
        stats = camera.get_stats()
        if self.enabled:
            stages = " ".join(
                f"{name}={total / self._loops * 1000:.1f}/{maximum * 1000:.1f}ms"
                for name, (total, maximum) in self._timings.items()
            )
            logging.getLogger(__name__).info(
                "Camera received=%.1f FPS | displayed=%.1f FPS | redraw=%.1f Hz | "
                "queue=%d peak=%d | dropped=%d missing=%d decode_errors=%d | "
                "stage avg/max: %s",
                (stats["received"] - self._previous_received) / elapsed,
                self.display_fps, self._loops / elapsed,
                stats["queued"], stats["queue_peak"],
                stats["dropped"] - self._previous_dropped,
                self._missing_frames, self._decode_failures, stages,
            )
        self._previous_received = stats["received"]
        self._previous_dropped = stats["dropped"]
        self._started = now
        self._loops = self._fresh_frames = self._missing_frames = self._decode_failures = 0
        self._timings.clear()
