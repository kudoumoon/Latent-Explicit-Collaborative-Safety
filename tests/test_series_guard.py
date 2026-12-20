"""Synthetic control-plane tests. No CUDA driver, weights, or task processes needed."""
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.E4_27_binding.capacity import State, GIB
from scripts.gpu_allocation import (Conflict, Continuity, LiveDevice, finish_own, progress,
                                    supervise)
from scripts.goal_series import budget, history, release_window
from scripts.series_check import fingerprint

BASE = State("GPU-test", 31*GIB, 0, 0, ((111, 88, "S", 16*GIB),))


def changed(signal="S", used=16, start=88):
    return replace(BASE, peers=((111, start, signal, used*GIB),))


class GuardTests(unittest.TestCase):
    def test_cpu_states_release_and_departure(self):
        g = Continuity(BASE)
        for s in ("R", "D", "S"):
            g.check(replace(changed(s), sm=100, engine=80, owned=20*GIB, free=9*GIB), {999})
        g.check(changed(used=15), set())
        g.check(replace(BASE, peers=()), set())
        self.assertEqual((g.transitions, g.left, g.released), (3, 1, GIB))
        self.assertEqual((g.policy.cap, g.policy.allocator), (22, 20))
        with self.assertRaisesRegex(Conflict, "new_compute"):
            g.check(BASE, set())

    def test_no_new_id_activity_resume_or_growth(self):
        peer = (112, 12, "S", GIB)
        for state, ids, reason in (
            (changed(used=17), set(), "allocation_grew"),
            (changed(start=90), set(), "reused"),
            (changed(signal="?"), set(), "unknown"),
            (replace(BASE, peers=BASE.peers+(peer,)), set(), "new_compute"),
            (replace(BASE, uuid="other"), set(), "device_changed"),
            (BASE, {111}, "resident_device"),
            (replace(BASE, free=7*GIB-1), set(), "below"),
            (replace(BASE, owned=22*GIB+1), set(), "memory_cap"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(Conflict, reason):
                Continuity(BASE).check(state, ids)
        g = Continuity(BASE)
        g.check(changed(used=15), set())
        with self.assertRaisesRegex(Conflict, "allocation_grew"):
            g.check(changed(used=16), set())
        with self.assertRaisesRegex(Conflict, "resumed"):
            Continuity(changed(signal="T")).check(BASE, set())

    def test_empty_slot(self):
        initial = replace(BASE, free=45*GIB, peers=())
        g = Continuity(initial)
        self.assertEqual((g.policy.cap, g.policy.allocator), (37, 35))
        with self.assertRaisesRegex(Conflict, "new_compute"):
            g.check(BASE, set())
        with self.assertRaisesRegex(Conflict, "not_admitted"):
            Continuity(replace(BASE, free=29*GIB))

    def test_live_uuid_and_failed_sensor(self):
        a, b = Mock(uuid=BASE.uuid), Mock(uuid="different")
        a.d.value = b.d.value = 1
        with patch("scripts.gpu_allocation.Device", side_effect=[a, a, b]):
            device = LiveDevice(None, 0, BASE.uuid)
            with self.assertRaisesRegex(Conflict, "uuid"):
                device.sample()
        source = Mock()
        source.sample.return_value = BASE
        source.activity.side_effect = RuntimeError("NVML unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            Continuity(BASE).poll(source, 999)

    def test_only_child_and_terminate_first(self):
        for needs_kill in (True, False):
            proc = Mock()
            proc.poll.return_value = None
            proc.wait.side_effect = ([subprocess.TimeoutExpired("test", 2.), -9]
                                     if needs_kill else [-15])
            finish_own(proc)
            proc.terminate.assert_called_once()
            self.assertEqual(proc.kill.call_count, int(needs_kill))

    def test_last_sample_and_since_launch_deadline(self):
        device = Mock()
        device.sample.side_effect = [BASE, changed(used=17)]
        device.activity.return_value = set()
        child = Mock(pid=900, returncode=0)
        child.poll.return_value = 0
        with tempfile.TemporaryDirectory() as path, patch(
                "scripts.gpu_allocation.subprocess.Popen", return_value=child), patch(
                    "scripts.gpu_allocation.report"):
            with self.assertRaisesRegex(Conflict, "allocation_grew"):
                supervise(device, Continuity(BASE), [], {}, 2400, path, io.StringIO())
            child.kill.assert_not_called()
        guard = Mock()
        guard.stats.return_value = {}
        guard.poll.return_value = BASE
        with patch("scripts.gpu_allocation.subprocess.Popen", return_value=child), patch(
                "scripts.gpu_allocation.report"), patch("scripts.gpu_allocation.time.monotonic",
                                                        side_effect=(1, 3, 3, 3)):
            with self.assertRaisesRegex(Conflict, "limit_at_exit"):
                supervise(device, guard, [], {}, 1, ".", io.StringIO())

    def test_handoff_resets_on_alloc_or_nonzero_activity(self):
        g, dev = Mock(), Mock()
        g.poll.side_effect = [BASE, replace(BASE, engine=2), BASE, replace(BASE, owned=GIB),
                              BASE, BASE, BASE]
        g.ready.side_effect = Continuity(BASE).ready
        clock = iter(i for i in range(1, 8) for _ in range(2))
        with patch("scripts.goal_series.time.monotonic", side_effect=clock), patch(
                "scripts.goal_series.time.sleep"):
            release_window(g, dev, 123, 30, BASE.free)
        self.assertEqual(g.poll.call_count, 7)
        with self.assertRaisesRegex(Conflict, "handoff_idle"):
            release_window(g, dev, 123, -1, BASE.free)

    def test_queue_no_automatic_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base/"run_001"
            (path/"data").mkdir(parents=True)
            (path/"command").write_text("python -m scripts.goal_gpu experiments.E4_44_codec_null.run")
            (path/"log").write_text("queued")
            (path/"exit").write_text("75")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                history(base, "codec", 0, {})
            pin = fingerprint(path/"log")
            self.assertEqual(history(base, "codec", 0, {"run_001": pin}), ["run_001"])
            (path/"log").write_text('{"event": "launch"}')
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                history(base, "codec", 0, {"run_001": fingerprint(path/"log")})

    def test_partial_json_and_no_checkpoint_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            records = [dict(stage="generation"), dict(stage="checkpoint", seed=41501)]
            (p/"events.jsonl").write_text("".join(json.dumps(x)+"\n" for x in records)+"{")
            result = progress(p)
            self.assertTrue(result["incomplete_last_record"])
            self.assertEqual(result["last_complete_checkpoint"], 41501)
            self.assertEqual(result["generation_rows"], 1)

    def test_strict_budget(self):
        self.assertEqual(sum(budget("gen", i) for i in range(6)), 14361)
        self.assertEqual(sum(budget("video", i) for i in range(2)), 4800)
        with self.assertRaisesRegex(ValueError, "part"):
            budget("gen", 6)
