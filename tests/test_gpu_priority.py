from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from scripts.gpu_priority import claim, permitted, release


class PriorityTests(unittest.TestCase):
    def test_active_project_and_other_queue(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            now = time.time()
            claim(root, "series", [0, 1], now+3600)
            for card in (0, 1):
                self.assertFalse(permitted(root, card, ""))
                self.assertTrue(permitted(root, card, "series"))
            with self.assertRaises(ValueError):
                claim(root, "second", [1], now+100)
            with patch("scripts.gpu_priority.time.time", return_value=now+3601):
                self.assertTrue(permitted(root, 0, "other"))
            release(root, "series")
            self.assertTrue(permitted(root, 1, "other"))
            self.assertEqual(len(list((root/"lecs-priority").glob("*.json"))), 2)

    def test_reject_outside_scope(self):
        with TemporaryDirectory() as d:
            for name, cards, seconds in (("../other", [0], 30), ("ok", [2], 30),
                                         ("ok", [0], -10), ("ok", [1], 86500)):
                with self.assertRaises(ValueError):
                    claim(Path(d), name, cards, time.time()+seconds)
