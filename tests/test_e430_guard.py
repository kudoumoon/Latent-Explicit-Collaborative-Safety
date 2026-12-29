"""Scheduler V3 resource tests. CUDA counters and NVML are mocked."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from experiments.E4_27_binding.capacity import GIB, State
from scripts.goal_gpu import devices_from_env, downward, eligible, select, telemetry
from scripts.gpu_plan import profile, STREAM, ROUNDTRIP, PREFIX


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.task = self.root/"run_001"
        self.task.mkdir()
        (self.root/"workspace/research_control").mkdir(parents=True)
        env = patch.dict(os.environ, {"W": d.name, "LECS_PRIORITY": ""})
        env.start()
        self.addCleanup(env.stop)
        self.plan = profile("gen")
        self.active = State("GPU-test", self.plan.need, 100, 100, ((123, 1234, "R", 14*GIB),))

    def test_native_peaks_from_records_and_update(self):
        root = Path(__file__).resolve().parents[1]/"docs/goal"
        for path, expected in (("E4_27/complete/E4_27_binding/run_20261220_112958_311718", STREAM),
                               ("E4_30/capture", ROUNDTRIP), ("E4_34/capture", PREFIX)):
            receipt = json.loads((root/path/"record.json").read_bytes())
            end = json.loads((root/path/"events.jsonl").read_bytes().splitlines()[-1])
            self.assertEqual((end["allocated"], end["reserved"],
                              receipt.get("child_exit", receipt)["peak"]), expected)
        p = self.plan
        updated = p.measured({"allocated": 15*GIB, "reserved": 16*GIB}, 17*GIB, 600, "run_a")
        self.assertGreater(updated.need, p.need)
        self.assertGreater(profile("codec").need, p.need)
        with self.assertRaisesRegex(ValueError, "unprofiled"):
            profile("unapproved")

    def test_raw_peaks_separate_from_capacity_envelope(self):
        low = dict(allocated=10*GIB, reserved=11*GIB)
        peak = 11*GIB
        p = self.plan.measured(low, peak, 405, "one")
        self.assertEqual(p.record()["observed"], (10*GIB, 11*GIB, peak))
        self.assertEqual(p.reserve_basis, STREAM[1]+self.plan.workspace)
        self.assertEqual(p.need, self.plan.need)
        # A short NVML sample can be below the allocator high water mark.
        high = p.measured(dict(allocated=14*GIB, reserved=15*GIB), 14*GIB, 412, "two")
        last = high.measured(low, peak, 410, "three")
        self.assertEqual(last.observed, p.observed)
        self.assertEqual(last.source, "three")
        self.assertEqual(last.need, high.need)
        self.assertGreater(last.need, p.need)

    def test_busy_device_selected_on_first_tick(self):
        dev = Mock()
        dev.sample.return_value = self.active
        with patch("scripts.goal_gpu.time.sleep") as timer:
            selected, state, lock = select([(1, dev)], time.monotonic()+2, self.plan, self.task)
            lock.close()
            self.assertIs(selected, dev)
            timer.assert_not_called()
        self.assertTrue(eligible(state, self.plan))
        self.assertFalse(eligible(state, self.plan, 1))
        self.assertEqual(downward([4, 2, 12, 11]), 2)

    def test_both_busy_ranked_and_race_rechecked(self):
        a, b = Mock(), Mock()
        a.sample.return_value = self.active
        b.sample.return_value = replace(self.active, sm=10, engine=20)
        dev, _, lock = select([(0, a), (1, b)], time.monotonic()+2, self.plan, self.task)
        lock.close()
        self.assertIs(dev, b)
        b.sample.side_effect = [b.sample.return_value, replace(self.active, free=0)]
        dev, _, lock = select([(0, a), (1, b)], time.monotonic()+2, self.plan, self.root)
        lock.close()
        self.assertIs(dev, a)
        row = json.loads((self.root/"admission.jsonl").read_text())
        self.assertEqual(row["reason"], "memory_recheck")
        self.assertEqual((row["recheck_free"], row["fresh_free"], row["applied_variation"]),
                         (0, 0, self.active.free))

    def test_poll_every_second_and_no_zero_window(self):
        a, b = Mock(), Mock()
        a.sample.return_value = replace(self.active, free=1)
        b.sample.side_effect = [a.sample.return_value, self.active, self.active]
        with patch("scripts.goal_gpu.time.sleep") as timer:
            dev, _, lock = select([(0, a), (1, b)], time.monotonic()+2, self.plan, self.task)
            lock.close()
            self.assertIs(dev, b)
            self.assertEqual(a.sample.call_count, 2)
            self.assertEqual(timer.call_count, 1)
            self.assertTrue(.8 < timer.call_args.args[0] <= 1)
            rows = list(map(json.loads, (self.task/"admission.jsonl").read_text().splitlines()))
            self.assertEqual([r["card"] for r in rows], [0, 1, 0])

    def test_final_drop_retains_ticket_and_chooses_other_card(self):
        a, b, verify = Mock(), Mock(), Mock()
        idle = replace(self.active, free=self.plan.need+2*GIB, sm=1)
        a.sample.side_effect = [idle, idle, self.active]
        b.sample.return_value = self.active
        dev, _, lock = select([(0, a), (1, b)], time.monotonic()+2,
                              self.plan, self.task, verify)
        lock.close()
        self.assertIs(dev, b)
        self.assertEqual(verify.call_count, 2)
        row = json.loads((self.task/"admission.jsonl").read_text())
        self.assertEqual(row["reason"], "last_drop")
        self.assertEqual((row["free"], row["recheck_free"], row["fresh_free"],
                          row["applied_variation"]),
                         (idle.free, idle.free, self.active.free, 2*GIB))
        self.assertEqual(len(list(self.root.rglob("closed_ready_*.json"))), 1)

    def test_both_devices_mandatory_and_distinct(self):
        with patch("scripts.goal_gpu.LiveDevice", side_effect=lambda lib, i, u: Mock(uuid=u)):
            for spec in ("0=GPU-a", "0=GPU-a,1=GPU-a", "1=GPU-a,1=GPU-b"):
                with patch.dict(os.environ, {"LECS_DEVICES": spec}), self.assertRaises(ValueError):
                    devices_from_env(None)
            with patch.dict(os.environ, {"LECS_DEVICES": "1=GPU-b,0=GPU-a"}):
                self.assertEqual(len(devices_from_env(None)), 2)

    def test_two_jobs_can_fit_without_head_of_line_blocking(self):
        from scripts.gpu_priority import ready
        control = self.root/"workspace/research_control"
        a, b = Mock(), Mock()
        a.sample.return_value = replace(self.active, free=25*GIB)
        b.sample.return_value = replace(self.active, free=21*GIB)
        codec = profile("codec")
        with ready(control, "codec", "", codec.rank, codec.need, codec.seconds, [0, 1]):
            dev, _, lock = select([(0, a), (1, b)], time.monotonic()+2, self.plan, self.task)
            lock.close()
            self.assertIs(dev, b)

    def test_cuda_telemetry(self):
        cuda, stop = Mock(), Mock()
        cuda.memory_allocated.return_value = 1
        cuda.memory_reserved.return_value = 2
        cuda.max_memory_allocated.return_value = 3
        cuda.max_memory_reserved.return_value = 4
        stop.wait.side_effect = [False, True]
        f = self.task/"torch.jsonl"
        with f.open("x") as out:
            telemetry(cuda, f, stop, out)
        rows = list(map(json.loads, f.read_text().splitlines()))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["peak_reserved"], 4)
        cuda.synchronize.assert_not_called()
