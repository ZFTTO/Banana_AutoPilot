import unittest

import numpy as np

from configs import DisplayConfig
from core.display import Display


class DisplayTests(unittest.TestCase):
    def test_default_window_uses_shared_layout_dimensions(self):
        config = DisplayConfig()

        self.assertEqual(config.window_width, 814)
        self.assertEqual(config.window_height, 622)

    def test_resize_frame_uses_configured_image_area(self):
        source = np.zeros((240, 320, 3), dtype=np.uint8)
        source_before_resize = source.copy()
        display = Display(config=DisplayConfig())

        resized = display.resize_frame(source)

        self.assertEqual(resized.shape, (540, 720, 3))
        np.testing.assert_array_equal(source, source_before_resize)

    def test_command_bar_values_are_clamped(self):
        self.assertEqual(Display._clamp(1.5), 1.0)
        self.assertEqual(Display._clamp(-1.5), -1.0)
        self.assertEqual(Display._clamp(0.25), 0.25)


if __name__ == "__main__":
    unittest.main()
