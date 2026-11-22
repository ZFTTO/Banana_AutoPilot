import unittest
from unittest.mock import patch

import pygame

from workflows.replay import _configure_replay_events


class ReplayEventTests(unittest.TestCase):
    def test_replay_allows_only_keyboard_and_quit_events(self):
        with (
            patch("pygame.event.set_blocked") as set_blocked,
            patch("pygame.event.set_allowed") as set_allowed,
            patch("pygame.event.clear") as clear,
        ):
            _configure_replay_events()

        set_blocked.assert_called_once_with(None)
        set_allowed.assert_called_once_with((pygame.QUIT, pygame.KEYDOWN))
        clear.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
