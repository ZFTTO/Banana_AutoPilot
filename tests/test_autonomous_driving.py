import unittest

from workflows.autonomous_driving import DriveMode


class DriveModeTests(unittest.TestCase):
    def test_drive_mode_toggles_in_both_directions(self):
        self.assertIs(DriveMode.MANUAL.toggled(), DriveMode.AUTO)
        self.assertIs(DriveMode.AUTO.toggled(), DriveMode.MANUAL)


if __name__ == "__main__":
    unittest.main()
