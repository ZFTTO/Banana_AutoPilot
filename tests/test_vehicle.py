import threading
import unittest
from unittest.mock import patch

import websocket

from core.vehicle import VehicleClient


class VehicleClientTests(unittest.TestCase):
    def test_stop_command_is_confirmed_after_socket_send(self):
        sent_messages = []
        connected = threading.Event()

        class FakeSocket:
            def settimeout(self, timeout):
                connected.set()

            def send(self, message):
                sent_messages.append(message)

            def recv(self):
                raise websocket.WebSocketTimeoutException()

            def close(self):
                pass

        client = VehicleClient("ws://example.invalid", send_interval=0.001)
        with patch(
            "core.vehicle.websocket.create_connection",
            return_value=FakeSocket(),
        ):
            client.start()
            self.assertTrue(connected.wait(1.0))
            self.assertTrue(client.send_stop_and_wait(timeout=1.0))
            client.stop()

        self.assertIn("0.00 0.00", sent_messages)


if __name__ == "__main__":
    unittest.main()
