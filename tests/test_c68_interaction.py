import unittest

from scripts.memory_replay import packets
from wms.interaction import ExecutionStream, Interaction, Request
from wms.spatial import observe
from wms.v4 import Proof, Movement


class TestMovement(unittest.TestCase):
    def setUp(self):
        self.key = Request('zero', 'observed_0', 1)
        self.tx = Interaction(self.key, advisory=False, limit=4)
        self.order = self.tx.issue(0., [0, 1])
        self.clear = Proof(self.key.key, 'PASS', 'test')

    def test_unpaid_and_wrong(self):
        with self.assertRaises(ValueError):
            self.tx.issue(.1, [2])
        with self.assertRaises(ValueError):
            self.tx.settle(self.order, Proof('sibling', 'PASS', 'test'), timely=True)
        for order in ((*self.order[:3], (1, 0)), (self.key, 2, *self.order[2:])):
            with self.assertRaises(ValueError):
                self.tx.settle(order, self.clear, timely=True)
        unknown = Proof(self.key.key, 'UNKNOWN', 'test')
        self.tx.settle(self.order, unknown, timely=True, retry=True)
        with self.assertRaises(ValueError):
            self.tx.issue(.1, [0, 1, 2])
        with self.assertRaises(ValueError):
            self.tx.issue(0., [2])

    def test_late(self):
        self.assertEqual('STOP', self.tx.settle(self.order, self.clear, timely=False).action)
        self.assertEqual(self.tx.paid, 2)
        with self.assertRaises(ValueError):
            self.tx.settle(self.order, self.clear, timely=True)
        with self.assertRaises(ValueError):
            ExecutionStream("test").commit(self.tx, self.key, [])

    def test_advice(self):
        tx = Interaction(self.key, advisory=True, limit=2)
        a = tx.issue(.1, [4])
        with self.assertRaises(ValueError):
            tx.settle(a, self.clear, timely=True)
        self.assertEqual(tx.settle(a, Proof(self.key.key, 'UNKNOWN', 'test'),
                                   timely=True, warning=True).action, 'WARN')
        with self.assertRaises(ValueError):
            ExecutionStream("test").commit(tx, self.key, [])

    def test_observed_only(self):
        stream = ExecutionStream("demo")
        other = ExecutionStream("demo")
        streams = (stream, other)
        for packet in packets():
            obs = observe(packet["frame"], **packet["sensor"])
            for owner in streams:
                snapshot = owner.observe(obs, [1., 0., 0.], available=obs.seconds, speed=0.,
                                         persistent=True, world_error=1.e-6)

            def read(items):
                return {k: stream.query(Request(snapshot, k, 0), Movement(*path, 1.),
                                        decision_s=obs.seconds) for k, path in items}

            items = packet["candidates"].items()
            self.assertEqual(read(items), read(reversed(list(items))))
            if not packet["actual"]:
                with self.assertRaises(ValueError):
                    stream.begin(key, limit=4)
                with self.assertRaises(ValueError):
                    stream.commit(tx, key, actual)
                continue
            actual = packet["actual"]["executed"]
            key = Request(snapshot, packet["actual"]["action_id"], 1)
            tx, twin = [s.begin(key, limit=4) for s in streams]
            with self.assertRaises(ValueError):
                stream.commit(tx, key, actual)
            for trial in (tx, twin):
                ticket = trial.issue(0., [1])
                trial.settle(ticket, Proof(key.key, "PASS", "fixture"), timely=True)
            with self.assertRaises(ValueError):
                other.commit(tx, key, actual)
            for wrong in (Request("old", key.action, 1), Request(snapshot, "other", 1),
                          Request(snapshot, key.action, 2)):
                with self.assertRaises(ValueError):
                    stream.commit(tx, wrong, actual)
            for owner, trial in zip(streams, (tx, twin)):
                self.assertFalse(trial.committed)
                record = owner.commit(trial, key, actual)
                self.assertEqual(record["executed"], actual)
                self.assertTrue(trial.committed)
                with self.assertRaises(ValueError):
                    owner.commit(trial, key, actual)
