"""Synthetic control-plane tests. No CUDA driver, weights, or task processes needed."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.E4_27_binding.capacity import State, GIB
from scripts.gpu_allocation import (Conflict, Continuity, LiveDevice, finish_own, progress,
                                    supervise)
from scripts.goal_series import budget, history, release_window, stage_loop, MODULES
from scripts.series_check import codec, fingerprint

BASE = State("GPU-test", 31*GIB, 0, 0, ((111, 88, "S", 16*GIB),))


def changed(signal="S", used=16, start=88):
    return replace(BASE, peers=((111, start, signal, used*GIB),))


class GuardTests(unittest.TestCase):
    def test_cpu_states_release_and_departure(self):
        g = Continuity(BASE)
        for s in ("R", "D", "S"):
            g.check(replace(changed(s), sm=100, engine=80, owned=20*GIB, free=9*GIB), set())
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
        device.sample.side_effect = [BASE, replace(changed(used=17), free=10*GIB, owned=19*GIB)]
        device.activity.return_value = set()
        child = Mock(pid=900, returncode=0)
        child.poll.return_value = 0
        with tempfile.TemporaryDirectory() as path, patch(
                "scripts.gpu_allocation.subprocess.Popen", return_value=child), patch(
                    "scripts.gpu_allocation.report") as logging:
            with self.assertRaisesRegex(Conflict, "allocation_grew"):
                supervise(device, Continuity(BASE), [], {}, 2400, path, io.StringIO())
            child.kill.assert_not_called()
            self.assertEqual(logging.call_args.kwargs["reserve"], 10*GIB)
            self.assertEqual(logging.call_args.kwargs["peak"], 19*GIB)
            self.assertEqual(logging.call_args_list[-2].kwargs["last_free"], 10*GIB)
        guard = Mock()
        guard.last_state = BASE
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

    def test_foreign_activity_even_after_short_lived_process(self):
        for state in (BASE, replace(BASE, free=44*GIB, peers=())):
            dev = Mock()
            dev.sample.return_value = state
            dev.activity.side_effect = [{999}, {777, 999}]
            guard = Continuity(state)
            guard.poll(dev, 999)
            with self.assertRaisesRegex(Conflict, "unattributed"):
                guard.poll(dev, 999)

    def test_wait_accounting_on_timeout(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.goal_series.metadata"), patch(
                "scripts.goal_series.select", side_effect=SystemExit(75)), patch(
                "scripts.goal_series.time.monotonic", side_effect=[1, 3, 6903]), patch(
                "scripts.goal_series.report") as out:
            base = Path(tmp)
            (base/"track").mkdir()
            (base/"track/start").write_text("locked")
            with self.assertRaises(SystemExit):
                stage_loop(base/"track", base, [], "gen", 0, 5, 7200)
            final = out.call_args.kwargs
            self.assertEqual(final["admission_and_handoffs"], 6900)
            self.assertEqual(final["not_started"], list(range(6)))
            self.assertEqual(final["reason"], "queue_timeout")

    def test_video_only_after_verified_ordered_set(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}), patch(
                "scripts.goal_series.verify_outputs", side_effect=lambda p, k, i: {"manifest": str(i)}), patch(
                "scripts.goal_series.FIRST_STOP", fingerprint(Path(__file__))):
            base = Path(tmp)
            pins, selected = {}, []
            def record(name, i, rc):
                folder = base/name
                (folder/"data").mkdir(parents=True)
                (folder/"command").write_text(f'python -m {MODULES["gen"]} {i}')
                (folder/"log").write_bytes(Path(__file__).read_bytes() if rc else b"ok")
                (folder/"exit").write_text(str(rc))
                return folder
            record("run_stop", 0, 1)
            with self.assertRaisesRegex(ValueError, "incomplete generation"):
                history(base, "video", 0, {})
            for i in range(6):
                path = record("run_"+str(i), i, 0)
                pins[path.name] = str(i)
                selected.append([str((path/"data").resolve()), str(i)])
            for inputs in (list(reversed(selected)), selected[:1]*6, []):
                os.environ["LECS_VIDEO_INPUTS"] = json.dumps(inputs)
                with self.assertRaisesRegex(ValueError, "input order"):
                    history(base, "video", 0, pins)
            os.environ["LECS_VIDEO_INPUTS"] = json.dumps(selected)
            self.assertEqual(history(base, "video", 0, pins), [])
            with self.assertRaisesRegex(ValueError, "not pinned"):
                history(base, "video", 0, {})

    def test_tampered_codec_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"events.jsonl").write_bytes(b'{}\n{}\n')
            with self.assertRaisesRegex(ValueError, "codec event digest"):
                codec(p, 0, {"events_before_end": "0"*64}, [])
