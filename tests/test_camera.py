import unittest
import urllib.error
from time import monotonic
from unittest.mock import Mock, patch

from core.camera import CameraFrame, CameraStream


class CameraStreamTests(unittest.TestCase):
    def test_get_latest_frame_skips_older_queued_frames(self):
        stream = CameraStream("http://example.invalid/stream", queue_maxsize=2)
        first = CameraFrame(b"first", received_at=1.0)
        second = CameraFrame(b"second", received_at=2.0)
        stream._enqueue_frame(first)
        stream._enqueue_frame(second)

        self.assertEqual(stream.get_latest_frame(timeout=0), second)

    def test_stream_reconnects_after_open_failure(self):
        response = Mock()
        response.read.side_effect = [
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\nfirst\r\n--frame",
            b"",
        ]
        stream = CameraStream(
            "http://example.invalid/stream",
            queue_maxsize=1,
            reconnect_interval=0.01,
        )

        with patch(
            "core.camera.urllib.request.urlopen",
            side_effect=[urllib.error.URLError("offline"), response],
        ) as open_stream:
            stream.start()
            frame = stream.get_timed_frame(timeout=1.0)
            stream.stop()

        self.assertIsNotNone(frame)
        self.assertEqual(frame.jpeg_bytes, b"first")
        self.assertGreaterEqual(frame.received_at, monotonic() - 2.0)
        self.assertEqual(open_stream.call_count, 2)
        self.assertFalse(stream.is_running)
        response.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
