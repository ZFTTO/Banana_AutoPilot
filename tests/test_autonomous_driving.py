import unittest
from unittest.mock import Mock, patch
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pygame

from core.command import DriveCommand
from workflows.autonomous_driving import AutonomousDrivingWorkflow, DriveMode


class DriveModeTests(unittest.TestCase):
    def test_drive_mode_toggles_in_both_directions(self):
        self.assertIs(DriveMode.STOPPED.toggled(), DriveMode.AUTODRIVE)
        self.assertIs(DriveMode.AUTODRIVE.toggled(), DriveMode.STOPPED)


class WorkflowInputTests(unittest.TestCase):
    def setUp(self):
        self.workflow = AutonomousDrivingWorkflow.__new__(
            AutonomousDrivingWorkflow
        )
        self.workflow.mode = DriveMode.STOPPED
        self.workflow.auto_command = DriveCommand(0.5, -0.25)
        self.workflow.inference_milliseconds = 12.0
        self.workflow.vehicle = Mock()

    @patch("workflows.autonomous_driving.pygame.event.get")
    def test_space_starts_autodrive(self, get_events):
        get_events.return_value = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
        ]

        self.assertTrue(self.workflow._process_input())

        self.assertIs(self.workflow.mode, DriveMode.AUTODRIVE)
        self.workflow.vehicle.send_command.assert_not_called()

    @patch("workflows.autonomous_driving.pygame.event.get")
    def test_space_stops_and_immediately_sends_zero(self, get_events):
        self.workflow.mode = DriveMode.AUTODRIVE
        get_events.return_value = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
        ]

        self.assertTrue(self.workflow._process_input())

        self.assertIs(self.workflow.mode, DriveMode.STOPPED)
        command = self.workflow.vehicle.send_command.call_args.args[0]
        self.assertEqual(command, DriveCommand())

    @patch("workflows.autonomous_driving.pygame.event.get")
    def test_q_exits(self, get_events):
        get_events.return_value = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_q)
        ]

        self.assertFalse(self.workflow._process_input())

    @patch("workflows.autonomous_driving.pygame.event.get")
    def test_window_close_exits(self, get_events):
        get_events.return_value = [pygame.event.Event(pygame.QUIT)]

        self.assertFalse(self.workflow._process_input())


class ProcessOnceTests(unittest.TestCase):
    def setUp(self):
        self.workflow = AutonomousDrivingWorkflow.__new__(
            AutonomousDrivingWorkflow
        )
        self.workflow.mode = DriveMode.AUTODRIVE
        self.workflow.auto_command = DriveCommand(0.5, -0.25)
        self.workflow.inference_milliseconds = 12.0
        self.workflow.last_frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.workflow.last_frame_received_at = None
        self.workflow.config = SimpleNamespace(
            runtime=SimpleNamespace(camera_stale_after=1.0)
        )
        self.workflow.camera = Mock()
        self.workflow.vehicle = Mock()
        self.workflow.display = Mock()
        self.workflow.predictor = Mock(
            model_name="test_model",
            device_name="cpu",
        )
        self.workflow._process_input = Mock(return_value=True)

    def test_offline_camera_stops_autodrive_and_sends_zero(self):
        self.workflow.camera.is_connected = False
        self.workflow.camera.get_latest_frame.return_value = None

        self.assertTrue(self.workflow.process_once())

        self.assertIs(self.workflow.mode, DriveMode.STOPPED)
        command = self.workflow.vehicle.send_command.call_args.args[0]
        self.assertEqual(command, DriveCommand())

    @patch("workflows.autonomous_driving.jpeg_to_cv_mat")
    def test_inference_error_stops_autodrive_and_sends_zero(self, decode):
        frame = np.ones((2, 2, 3), dtype=np.uint8)
        decode.return_value = frame
        self.workflow.camera.is_connected = True
        self.workflow.camera.get_latest_frame.return_value = SimpleNamespace(
            jpeg_bytes=b"jpeg",
            received_at=monotonic(),
        )
        self.workflow.predictor.predict.side_effect = RuntimeError("failed")

        self.assertTrue(self.workflow.process_once())

        self.assertIs(self.workflow.mode, DriveMode.STOPPED)
        command = self.workflow.vehicle.send_command.call_args.args[0]
        self.assertEqual(command, DriveCommand())


if __name__ == "__main__":
    unittest.main()
