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
from scripts.goal_series import budget, history, stage_loop, MODULES
from scripts.series_check import codec, fingerprint
from scripts.gpu_plan import profile

PLAN = profile("gen")

BASE = State("GPU-test", 31*GIB, 0, 0, ((111, 88, "S", 16*GIB),))


def changed(signal="S", used=16, start=88):
    return replace(BASE, peers=((111, start, signal, used*GIB),))


class GuardTests(unittest.TestCase):
    def test_shared_computation_never_fakes_a_conflict(self):
        for initial in (BASE, changed(signal="T"), replace(BASE, peers=())):
            guard = Continuity(initial, PLAN)
            for s in (changed("R", 17), changed("D", 19, 90), changed("?"),
                      replace(BASE, peers=BASE.peers+((112, 32, "R", GIB),)),
                      replace(BASE, peers=()), BASE):
                guard.check(replace(s, sm=100, engine=100, owned=12*GIB, free=4*GIB))
            self.assertEqual(guard.pressure, 6)
            self.assertEqual(guard.samples, 6)
            self.assertGreater(guard.transitions, 0)
            self.assertTrue(guard.ready(replace(BASE, sm=100, engine=100, free=PLAN.need)))
            self.assertFalse(guard.ready(replace(BASE, free=PLAN.need-1)))
            self.assertFalse(guard.ready(replace(BASE, owned=1)))
            with self.assertRaisesRegex(Conflict, "device_changed"):
                guard.check(replace(BASE, uuid="other"))
            with self.assertRaisesRegex(Conflict, "invalid_memory"):
                guard.check(replace(BASE, owned=2**64-1))
        with self.assertRaisesRegex(Conflict, "not_admitted"):
            Continuity(replace(BASE, free=PLAN.need-1), PLAN)

    def test_live_uuid_and_failed_sensor(self):
        a, b = Mock(uuid=BASE.uuid), Mock(uuid="different")
        a.d.value = b.d.value = 1
        with patch("scripts.gpu_allocation.Device", side_effect=[a, a, b]):
            device = LiveDevice(None, 0, BASE.uuid)
            with self.assertRaisesRegex(Conflict, "uuid"):
                device.sample()
        source = Mock()
        source.sample.return_value = BASE
        source.sample.side_effect = RuntimeError("NVML unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            Continuity(BASE, PLAN).poll(source, 999)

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
        device.sample.side_effect = [replace(changed(used=17), free=10*GIB, owned=15*GIB)]
        child = Mock(pid=900, returncode=0)
        child.poll.return_value = 0
        with tempfile.TemporaryDirectory() as p, patch(
                "scripts.gpu_allocation.subprocess.Popen", return_value=child), patch(
                    "scripts.gpu_allocation.report") as logging:
            peak, seconds = supervise(device, Continuity(BASE, PLAN), [], {}, 2400,
                                      Path(p)/"data", io.StringIO())
            child.kill.assert_not_called()
            self.assertEqual(logging.call_args.kwargs["reserve"], 10*GIB)
            self.assertEqual(peak, 15*GIB)
        guard = Mock()
        guard.last_state = BASE
        guard.stats.return_value = {}
        guard.poll.return_value = BASE
        with tempfile.TemporaryDirectory() as p, patch(
                "scripts.gpu_allocation.subprocess.Popen", return_value=child), patch(
                "scripts.gpu_allocation.report"), patch("scripts.gpu_allocation.time.monotonic",
                                                        side_effect=(1, 3, 3, 3)):
            with self.assertRaisesRegex(Conflict, "limit_at_exit"):
                supervise(device, guard, [], {}, 1, Path(p)/"data", io.StringIO())

    def test_v3_migration_is_not_generic_restart(self):
        from scripts import goal_series as g
        with tempfile.TemporaryDirectory() as p, patch.dict(os.environ, {"W": p}):
            base = Path(p)/"base"
            job = Path(p)/"workspace/incoming/batch38_c0b81f88c4"
            job.mkdir(parents=True)
            (job/"exit").write_text("130")
            (job/"bootstrap.log").write_text("parent")
            (job/"migration.json").write_text("stop")
            for name in ("run_a", g.MIGRATED):
                item = base/name
                (item/"data").mkdir(parents=True)
                (item/"exit").write_text("1")
                (item/"command").write_text(f'python -m {MODULES["gen"]} 0')
                (item/"commit").write_text("c0b81f88c4a7e0beab854fb433b7e16c6a667f44")
                (item/"log").write_text("KeyboardInterrupt" if name == g.MIGRATED else "first")
            pin = fingerprint(item/"log")
            allowed = {g.MIGRATED: pin}
            with patch.multiple(g, FIRST_STOP=fingerprint(base/"run_a/log"), MIGRATION_LOG=pin,
                                MIGRATION_PARENT=fingerprint(job/"bootstrap.log"),
                                MIGRATION_REASON=fingerprint(job/"migration.json")):
                self.assertEqual(history(base, "gen", 0, allowed), [g.MIGRATED])
                for file, payload in ((item/"log", "launch"), (job/"exit", "1"),
                                      (item/"data/extra", "value"), (item/"exit", "75")):
                    prior = file.read_bytes() if file.exists() else None
                    file.write_text(payload)
                    with self.assertRaises(ValueError):
                        history(base, "gen", 0, allowed)
                    if prior is None:
                        file.unlink()
                    else:
                        file.write_bytes(prior)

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
