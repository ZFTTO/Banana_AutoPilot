import unittest
from unittest.mock import Mock, patch

from core.camera_stream import CameraStream
from core.diagnostics import RecordingDiagnostics


class RecordingDiagnosticsTests(unittest.TestCase):
    def test_cached_redraws_do_not_inflate_display_fps(self):
        camera = Mock()
        camera.get_stats.return_value = dict(received=4, dropped=1, queued=2, queue_peak=3)
        with patch("core.diagnostics.perf_counter", side_effect=[0.0, 1.0, 2.0]):
            diagnostics = RecordingDiagnostics(enabled=True)
            diagnostics.update(camera, has_bytes=True, has_frame=True, timings={"wait": 0.01})
            with self.assertLogs("core.diagnostics", level="INFO") as logs:
                diagnostics.update(camera, has_bytes=False, has_frame=False, timings={"wait": 0.2})
        self.assertEqual(diagnostics.display_fps, 0.5)
        output = logs.output[0]
        self.assertIn("received=2.0 FPS", output)
        self.assertIn("redraw=1.0 Hz", output)
        self.assertIn("dropped=1 missing=1 decode_errors=0", output)
        self.assertIn("wait=105.0/200.0ms", output)

    def test_second_window_uses_deltas_and_reports_decode_failure(self):
        camera = Mock()
        camera.get_stats.side_effect = [
            dict(received=4, dropped=1, queued=2, queue_peak=3),
            dict(received=6, dropped=1, queued=0, queue_peak=2),
        ]
        with patch("core.diagnostics.perf_counter", side_effect=[0.0, 2.0, 4.0]):
            diagnostics = RecordingDiagnostics(enabled=True)
            with self.assertLogs("core.diagnostics", level="INFO"):
                diagnostics.update(camera, has_bytes=True, has_frame=True, timings={})
            with self.assertLogs("core.diagnostics", level="INFO") as logs:
                diagnostics.update(camera, has_bytes=True, has_frame=False, timings={})
        self.assertEqual(diagnostics.display_fps, 0.0)
        self.assertIn("received=1.0 FPS", logs.output[0])
        self.assertIn("dropped=0 missing=0 decode_errors=1", logs.output[0])

    def test_stream_counts_received_and_dropped_frames(self):
        stream = CameraStream("http://example.invalid/stream", queue_maxsize=1)
        response = Mock()
        response.read.side_effect = [
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\nfirst\r\n"
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\nsecond\r\n--frame",
            b"",
        ]
        stream._running.set()
        with patch("core.camera_stream.urllib.request.urlopen", return_value=response):
            stream._poll()
        self.assertEqual(stream.get_frame(timeout=0), b"second")
        self.assertEqual(stream.get_stats(), dict(received=2, dropped=1, queued=0, queue_peak=1))
        self.assertEqual(stream.get_stats()["queue_peak"], 0)
        self.assertFalse(stream.is_running)
        response.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
