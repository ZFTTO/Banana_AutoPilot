"""Receive timestamped JPEG frames from an MJPEG camera stream."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import logging
from queue import Empty, Full, Queue
import threading
import time
from typing import Any
import urllib.request

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraFrame:
    jpeg_bytes: bytes
    received_at: float


class CameraStream:
    """Read an MJPEG stream in the background and reconnect after failures."""

    def __init__(
        self,
        stream_url: str,
        queue_maxsize: int = 8,
        reconnect_interval: float = 2.0,
    ) -> None:
        self._url = stream_url
        self._queue: Queue[CameraFrame] = Queue(maxsize=queue_maxsize)
        self._reconnect_interval = reconnect_interval

        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._connected = threading.Event()
        self._stop_requested = threading.Event()

        self._stream: Any = None
        self._stream_lock = threading.Lock()

    def start(self) -> None:
        if self._running.is_set():
            return

        self._stop_requested.clear()
        self._running.set()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        logger.info("Camera stream started: %s", self._url)

    def stop(self) -> None:
        self._running.clear()
        self._stop_requested.set()
        self._close_stream()

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        self._clear_queue()
        logger.info("Camera stream stopped")

    def get_frame(self, timeout: float | None = 0.5) -> bytes | None:
        """Return the next JPEG without its timing metadata."""
        frame = self.get_timed_frame(timeout)
        return frame.jpeg_bytes if frame is not None else None

    def get_timed_frame(
        self,
        timeout: float | None = 0.5,
    ) -> CameraFrame | None:
        """Return the next frame in receive order."""
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def get_latest_frame(
        self,
        timeout: float | None = 0.5,
    ) -> CameraFrame | None:
        """Return the newest frame and discard older queued frames."""
        latest = self.get_timed_frame(timeout)
        if latest is None:
            return None

        while True:
            try:
                latest = self._queue.get_nowait()
            except Empty:
                return latest

    def flush(self) -> None:
        self._clear_queue()

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    def _poll(self) -> None:
        while self._running.is_set():
            stream = None
            try:
                logger.info("Connecting to camera stream: %s", self._url)
                stream = urllib.request.urlopen(self._url, timeout=5.0)
                with self._stream_lock:
                    self._stream = stream

                self._connected.set()
                logger.info("Camera stream connected")
                self._read_stream(stream)
            except Exception as error:
                if self._running.is_set():
                    logger.warning("Camera stream error: %s", error)
            finally:
                self._connected.clear()
                self._close_stream(stream)

            if self._running.is_set():
                logger.info(
                    "Reconnecting to camera stream in %.1f seconds",
                    self._reconnect_interval,
                )
                self._stop_requested.wait(self._reconnect_interval)

        self._connected.clear()
        self._running.clear()

    def _read_stream(self, stream: Any) -> None:
        boundary = b"--frame"
        buffer = b""

        while self._running.is_set():
            chunk = stream.read(8192)
            if not chunk:
                raise ConnectionError("camera stream closed")

            buffer += chunk
            while True:
                boundary_start = buffer.find(boundary)
                if boundary_start < 0:
                    break

                header_end = buffer.find(b"\r\n\r\n", boundary_start)
                if header_end < 0:
                    break

                payload_start = header_end + 4
                next_boundary = buffer.find(boundary, payload_start)
                if next_boundary < 0:
                    break

                jpeg_bytes = buffer[payload_start:next_boundary].rstrip(b"\r\n")
                buffer = buffer[next_boundary:]
                if jpeg_bytes:
                    self._enqueue_frame(
                        CameraFrame(
                            jpeg_bytes=jpeg_bytes,
                            received_at=time.monotonic(),
                        )
                    )

    def _enqueue_frame(self, frame: CameraFrame) -> None:
        try:
            self._queue.put_nowait(frame)
        except Full:
            with suppress(Empty):
                self._queue.get_nowait()
            self._queue.put_nowait(frame)

    def _clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def _close_stream(self, expected_stream: Any = None) -> None:
        with self._stream_lock:
            if expected_stream is not None and self._stream is not expected_stream:
                return
            stream = self._stream
            self._stream = None

        if stream is not None:
            with suppress(Exception):
                stream.close()


def jpeg_to_cv_mat(jpeg_bytes: bytes) -> np.ndarray | None:
    """Decode JPEG bytes into an OpenCV BGR image."""
    if not jpeg_bytes:
        return None
    encoded_image = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
