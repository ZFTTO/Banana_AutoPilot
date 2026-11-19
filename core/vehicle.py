"""Send driving commands to the vehicle over WebSocket."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from queue import Empty, Full, Queue
import threading
import time
from typing import Any

import websocket

from core.command import DriveCommand

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _OutgoingCommand:
    payload: str
    sent: threading.Event | None = None


class VehicleClient:
    """Keep a WebSocket connection alive and send the newest command."""

    def __init__(self, ws_url: str, send_interval: float = 0.025) -> None:
        self._url = ws_url
        self._send_interval = send_interval
        self._queue: Queue[_OutgoingCommand] = Queue(maxsize=1)

        self._telemetry: dict[str, Any] | None = None
        self._telemetry_lock = threading.Lock()

        self._socket: websocket.WebSocket | None = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._accepting_commands = threading.Event()
        self._stop_requested = threading.Event()
        self._connected = threading.Event()

    def start(self) -> None:
        if self._running.is_set():
            return

        self._stop_requested.clear()
        self._accepting_commands.set()
        self._running.set()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._accepting_commands.clear()
        self._running.clear()
        self._stop_requested.set()

        if self._socket is not None:
            self._socket.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def send_command(self, command: DriveCommand) -> None:
        """Queue a command, replacing any command not yet sent."""
        if not self._accepting_commands.is_set():
            return
        self._replace_pending_command(
            _OutgoingCommand(self._format_command(command))
        )

    def send_stop_and_wait(self, timeout: float = 1.0) -> bool:
        """Queue a zero command and wait until the socket writes it."""
        if not self._running.is_set():
            return False

        self._accepting_commands.clear()
        sent = threading.Event()
        self._replace_pending_command(_OutgoingCommand("0.00 0.00", sent))
        return sent.wait(timeout)

    def get_telemetry(self) -> dict[str, Any] | None:
        with self._telemetry_lock:
            return self._telemetry.copy() if self._telemetry is not None else None

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    @staticmethod
    def _format_command(command: DriveCommand) -> str:
        return f"{command.throttle:.2f} {command.steering:.2f}"

    def _replace_pending_command(self, command: _OutgoingCommand) -> None:
        try:
            self._queue.put_nowait(command)
        except Full:
            try:
                self._queue.get_nowait()
            except Empty:
                pass
            self._queue.put_nowait(command)

    def _poll(self) -> None:
        while self._running.is_set():
            try:
                logger.info("Connecting to WebSocket server: %s", self._url)
                self._socket = websocket.create_connection(self._url, timeout=5.0)
                self._socket.settimeout(0.01)
                self._connected.set()
                logger.info("WebSocket connected")
                self._communicate()
            except Exception as error:
                if self._running.is_set():
                    logger.error("WebSocket connection error: %s", error)
            finally:
                self._connected.clear()
                if self._socket is not None:
                    self._socket.close()
                    self._socket = None

            if self._running.is_set():
                logger.info("Reconnecting to WebSocket server in 2 seconds")
                self._stop_requested.wait(2.0)

    def _communicate(self) -> None:
        if self._socket is None:
            return

        while self._running.is_set():
            try:
                command = self._queue.get_nowait()
            except Empty:
                command = None

            if command is not None:
                self._socket.send(command.payload)
                if command.sent is not None:
                    command.sent.set()

            try:
                response = self._socket.recv()
                if response:
                    telemetry = json.loads(response)
                    with self._telemetry_lock:
                        self._telemetry = telemetry
            except websocket.WebSocketTimeoutException:
                pass

            time.sleep(self._send_interval)
