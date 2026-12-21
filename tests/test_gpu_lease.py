"""CUDA-free checks of reservation, real kernel locks and V3 queue integration."""
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from experiments.E4_27_binding.capacity import State, MIB, signature
from scripts.gpu_lease import acquire, available, released, try_locks
from scripts.goal_gpu import select
from scripts.gpu_plan import profile


class Stub:
    def __init__(self, i, *samples):
        self.index = i
        self.samples = list(samples)
        self.uuid = samples[0].uuid

    def sample(self):
        if len(self.samples) > 1:
            return self.samples.pop(0)
        return self.samples[0]


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.ctrl = self.base/"workspace/research_control"
        self.root = self.ctrl/"gpu-reserve"
        self.root.mkdir(parents=True)
        self.pid = os.getpid()
        self.tick = signature(self.pid)[0]
        self.rec = dict(state="standby", pid=self.pid, start=self.tick,
                        uuid="GPU-one", time=time.time())
        self.one = State("GPU-one", 4*MIB, 91, 95,
                         ((self.pid, self.tick, "S", 30000*MIB), (567, 20, "S", 100*MIB)))
        self.two = State("GPU-two", 50*MIB, 0, 0, ())
        self.update()

    def update(self, **changes):
        (self.root/"0.json").write_text(json.dumps({**self.rec, **changes}))

    def test_only_verified_bytes_for_ranking(self):
        freed = available(self.ctrl, 0, self.one)
        self.assertEqual(freed.free, 30004*MIB)
        self.assertEqual(freed.peers, self.one.peers[1:])
        for change in (dict(pid=23), dict(start=1), dict(state="experiment"),
                       dict(time=time.time()-10), dict(uuid="GPU-wrong")):
            self.update(**change)
            self.assertIs(available(self.ctrl, 0, self.one), self.one)

    def test_single_wrong_order_dual_and_no_partial(self):
        with try_locks(self.ctrl, [1]) as single:
            self.assertTrue(single)
            with try_locks(self.ctrl, [0, 1]) as pair:
                self.assertFalse(pair)
                with try_locks(self.ctrl, [0]) as other:
                    self.assertTrue(other)
        with try_locks(self.ctrl, [0, 1]) as pair:
            self.assertEqual(len(pair), 2)
            for index in range(2):
                with try_locks(self.ctrl, [index]) as active:
                    self.assertFalse(active)
        for spec in ([1, 0], [1, 1], [2], []):
            with self.assertRaises(ValueError), try_locks(self.ctrl, spec):
                pass

    def test_blocked_gate_cannot_launch(self):
        with (self.root/"0.gate").open("a") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            self.assertFalse(released(self.ctrl, 0, time.monotonic()+.02))
            self.assertTrue(released(self.ctrl, 1, time.monotonic()+.1))
        self.assertTrue(released(self.ctrl, 0, time.monotonic()+.1))

    def test_native_v3_acquires_and_waits_for_true_memory(self):
        fresh = State(self.one.uuid, 29999*MIB, 100, 99, self.one.peers[1:])
        dev = Stub(0, self.one, fresh)
        run = self.base/"run_lecs"
        run.mkdir()
        with patch.dict(os.environ, {"W": str(self.base)}):
            got, actual, lock = select([(0,dev),(1,Stub(1,self.two))],
                                       time.monotonic()+1, profile("gen"), run)
        with lock:
            self.assertIs(dev, got)
            self.assertIs(actual, fresh)

    def test_stale_ranking_cannot_admit_job(self):
        dev = Stub(0, self.one)
        with self.assertRaises(SystemExit) as cm:
            acquire(self.ctrl, {0:dev}, 500*MIB, .07, 0, 100, "must-not-start")
        self.assertEqual(cm.exception.code, 75)
        self.assertFalse(list((self.ctrl/"lecs-priority").glob("ready_*")))

    def test_dual_fds_held_for_process_lifetime(self):
        fds = acquire(self.ctrl, {0:Stub(0,self.one), 1:Stub(1,self.two)},
                      2*MIB, 1, 1, 1, "dual")
        try:
            for i in range(2):
                with try_locks(self.ctrl, [i]) as locks:
                    self.assertFalse(locks)
        finally:
            for fd in fds:
                os.close(fd)
        with try_locks(self.ctrl,[0,1]) as locks:
            self.assertTrue(locks)
