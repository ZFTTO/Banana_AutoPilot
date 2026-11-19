import unittest
from unittest.mock import Mock, patch

from configs import AppConfig
from core.camera import CameraFrame
from workflows.recording import RecordingWorkflow, frame_matches_command


class FrameMatchingTests(unittest.TestCase):
    def test_stale_frames_are_rejected(self):
        with patch("workflows.recording.monotonic", return_value=10.0):
            self.assertTrue(frame_matches_command(CameraFrame(b"jpeg", 9.9), 9.8, 0.15))
            self.assertFalse(frame_matches_command(CameraFrame(b"jpeg", 9.0), 8.9, 0.15))

    def test_frame_received_before_command_is_rejected(self):
        with patch("workflows.recording.monotonic", return_value=10.0):
            self.assertFalse(
                frame_matches_command(CameraFrame(b"jpeg", 9.9), 9.95, 0.15)
            )


class WorkflowCleanupTests(unittest.TestCase):
    def test_cleanup_continues_when_earlier_steps_fail(self):
        workflow = object.__new__(RecordingWorkflow)
        workflow.config = AppConfig()
        workflow.dataset = Mock()
        workflow.dataset.stop.side_effect = OSError("metadata failure")
        workflow.controller = Mock()
        workflow.camera = Mock()
        workflow.vehicle = Mock()
        workflow.vehicle.send_stop_and_wait.side_effect = OSError("socket failure")

        with patch("workflows.recording.pygame.quit") as quit_pygame:
            workflow.stop()

        workflow.dataset.stop.assert_called_once()
        workflow.controller.stop.assert_called_once()
        workflow.camera.stop.assert_called_once()
        workflow.vehicle.stop.assert_called_once()
        quit_pygame.assert_called_once()


if __name__ == "__main__":
    unittest.main()
