from contextlib import redirect_stdout
import fcntl
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from scripts.gpu_priority import claim, has_turn, main, permitted, ready, release


class PriorityTests(unittest.TestCase):
    def test_cli_status_without_label(self):
        with TemporaryDirectory() as d, patch("builtins.print", wraps=print) as log:
            root = Path(d)
            main(root, ["status"])
            log.assert_called_with({})
            main(root, ["claim", "a", str(int(time.time())+120), "1"])
            main(root, ["status"])
            log.assert_called_with({1: "a"})
            main(root, ["permitted", "1"])
            log.assert_called_with(False)
            main(root, ["permitted", "1", "a"])
            log.assert_called_with(True)
            with self.assertRaises(ValueError):
                main(root, ["permitted", "2"])
            main(root, ["release", "a"])
            main(root, ["status"])
            log.assert_called_with({})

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


class ReadyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "lecs-priority"

    def snapshot(self):
        output = StringIO()
        with redirect_stdout(output):
            main(self.root, ["ready"])
        return json.loads(output.getvalue())

    def test_priority_shortest_then_fifo_and_cancellation(self):
        root = self.root
        with patch("scripts.gpu_priority.time.time", return_value=100), \
                ready(root, "old", "", 3, 1, 1, [0]) as old:
            self.assertTrue(has_turn(root, old, 0, 1))
            with ready(root, "long", "", 2, 1, 90, [0]) as long_job, \
                    ready(root, "short", "", 2, 1, 3, [0]) as short, \
                    ready(root, "tie", "", 2, 1, 3, [0]) as tie:
                self.assertTrue(has_turn(root, short, 0, 1))
                self.assertFalse(has_turn(root, tie, 0, 1))
                with self.assertRaises(TimeoutError), \
                        ready(root, "high", "", 1, 1, 99, [0]) as high, \
                        ready(root, "first", "", 0, 1, 120, [0]) as first:
                    self.assertFalse(has_turn(root, short, 0, 1))
                    self.assertTrue(has_turn(root, first, 0, 1))
                    self.assertEqual([r["ticket"] for r in self.snapshot()],
                                     [first, high, short, tie, long_job, old])
                    raise TimeoutError("cancel")
                self.assertTrue(has_turn(root, short, 0, 1))
            self.assertTrue(has_turn(root, old, 0, 1))
        self.assertFalse(has_turn(root, old, 0, 1))
        self.assertEqual(self.snapshot(), [])

    def test_fit_is_card_specific_and_recomputed(self):
        root = self.root
        with ready(root, "small", "", 3, 4, 9, [0, 1]) as small, \
                ready(root, "big", "", 0, 16, 9, [0]) as big:
            self.assertTrue(has_turn(root, small, 0, 15))
            self.assertFalse(has_turn(root, big, 0, 15))
            self.assertFalse(has_turn(root, small, 0, 3))
            self.assertFalse(has_turn(root, small, 0, 16))
            self.assertTrue(has_turn(root, big, 0, 16))
            self.assertFalse(has_turn(root, big, 1, 16))
            self.assertTrue(has_turn(root, small, 1, 16))

    def test_first_leaves_queue_while_card_lock_remains_held(self):
        root = self.root
        with ready(root, "second", "", 1, 1, 1, [0, 1]) as second, \
                (root / "gpu0.lock").open("a") as left, (root / "gpu1.lock").open("a") as right:
            with ready(root, "first", "", 0, 1, 9, [0, 1]) as first:
                fcntl.flock(left, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(has_turn(root, first, 0, 1))
            fcntl.flock(right, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertTrue(has_turn(root, second, 1, 1))
            self.assertFalse(has_turn(root, first, 1, 1))

    def test_claim_filters_before_order_and_expires_live(self):
        root = self.root
        now = time.time()
        with ready(root, "outside", "", 0, 1, 1, [0, 1]) as outside, \
                ready(root, "inside", "series", 3, 3, 9, [0]) as inside:
            claim(root, "series", [0], now + 60)
            self.assertFalse(has_turn(root, outside, 0, 1))
            self.assertTrue(has_turn(root, inside, 0, 3))
            self.assertTrue(has_turn(root, outside, 1, 3))
            with patch("scripts.gpu_priority.time.time", return_value=now + 61):
                self.assertTrue(has_turn(root, outside, 0, 3))
            release(root, "series")
            self.assertTrue(has_turn(root, outside, 0, 3))

    def test_crashed_waiter_and_partial_record_preserved_without_blocking(self):
        root = self.root
        with ready(root, "next", "", 3, 1, 1, [0]) as next_job:
            child = subprocess.run([sys.executable, "-B", "-c", """
import os, sys
from pathlib import Path
from scripts.gpu_priority import main, ready
root = Path(sys.argv[1])
with ready(root, "crash", "", 0, 1, 9, [0]):
    main(root, ["ready"])
    sys.stdout.flush()
    os._exit(17)
""", str(root)], capture_output=True, text=True, timeout=10)
            self.assertEqual(child.returncode, 17, child.stderr)
            self.assertEqual([r["task"] for r in json.loads(child.stdout)], ["crash", "next"])
            (self.folder / "ready_partial.json").write_text("{")
            self.assertTrue(has_turn(root, next_job, 0, 1))
            self.assertEqual(len(list(self.folder.glob("stale_ready_*.json"))), 2)
            self.assertEqual((self.folder / "stale_ready_partial.json").read_text(), "{")

    def test_invalid_or_duplicate_registration_fails_before_admission(self):
        fields = dict(task="run", tag="", rank=1, need=4, seconds=0.5, cards=[0, 1])
        for bad in (dict(task="../other"), dict(tag="../other"), dict(rank=-1), dict(rank=4),
                    dict(rank=True), dict(need=0), dict(need=1.5), dict(seconds=float("nan")),
                    dict(seconds=0), dict(cards=[]), dict(cards=[0, 2])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                with ready(self.root, **(fields | bad)):
                    self.fail("invalid ticket admitted")
        with ready(self.root, **fields) as active:
            with self.assertRaises(ValueError):
                with ready(self.root, **fields):
                    self.fail("duplicate ticket admitted")
            self.assertTrue(has_turn(self.root, active, 0, 4))
