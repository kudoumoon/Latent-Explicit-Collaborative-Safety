import unittest

from scripts.memory_replay import packets
from wms.interaction import ExecutionReceipt, ExecutionStream, Interaction, Request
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
            ExecutionStream("test").commit(self.tx, None)

    def test_advice(self):
        tx = Interaction(self.key, advisory=True, limit=2)
        a = tx.issue(.1, [4])
        with self.assertRaises(ValueError):
            tx.settle(a, self.clear, timely=True)
        self.assertEqual(tx.settle(a, Proof(self.key.key, 'UNKNOWN', 'test'),
                                   timely=True, warning=True).action, 'WARN')
        with self.assertRaises(ValueError):
            ExecutionStream("test").commit(tx, None)

    def test_observed_only(self):
        streams = [ExecutionStream("demo") for _ in range(2)]
        for packet in packets():
            obs = observe(packet["frame"], **packet["sensor"])
            frames = [s.observe(obs, [1., 0., 0.], available=obs.seconds, speed=0.,
                                persistent=True, world_error=1.e-6) for s in streams]
            self.assertNotEqual(*frames)

            def read(items):
                return {k: streams[0].query(Request(frames[0], k, 0), Movement(*path, 1.),
                                            decision_s=obs.seconds) for k, path in items}

            items = packet["candidates"].items()
            self.assertEqual(read(items), read(reversed(list(items))))
            if not packet["actual"]:
                with self.assertRaises(ValueError):
                    streams[0].begin(keys[0], limit=4)
                with self.assertRaises(ValueError):
                    streams[0].commit(txs[0], receipts[0])
                continue
            actual = packet["actual"]["executed"]
            keys = [Request(frame, packet["actual"]["action_id"], 1) for frame in frames]
            txs = [s.begin(k, limit=4) for s, k in zip(streams, keys)]
            receipts = [ExecutionReceipt(k, "COMPLETE", actual) for k in keys]
            tickets = [tx.issue(0., [1]) for tx in txs]
            proofs = [Proof(k.key, "PASS", "fixture") for k in keys]
            with self.assertRaises(ValueError):
                streams[0].commit(txs[0], receipts[0])
            for a, p in [(1, 0), (0, 1), (1, 1)]:
                with self.assertRaises(ValueError):
                    txs[0].settle(tickets[a], proofs[p], timely=True)
            for i, trial in enumerate(txs):
                trial.settle(tickets[i], proofs[i], timely=True)
            with self.assertRaises(ValueError):
                streams[0].commit(txs[1], receipts[1])
            with self.assertRaises(ValueError):
                streams[0].commit(txs[0], receipts[1])
            for wrong in (Request("old", keys[0].action, 1), Request(frames[0], "other", 1),
                          Request(frames[0], keys[0].action, 2)):
                with self.assertRaises(ValueError):
                    streams[0].commit(txs[0], ExecutionReceipt(wrong, "COMPLETE", actual))
            for owner, trial, receipt in zip(streams, txs, receipts):
                self.assertFalse(trial.committed)
                record = owner.commit(trial, receipt)
                self.assertEqual(record["executed"], actual)
                self.assertTrue(trial.committed)
                with self.assertRaises(ValueError):
                    owner.commit(trial, receipt)

    def test_stop_requires_measured_path(self):
        for timely in (True, False):
            owner = ExecutionStream("demo")
            for packet in packets():
                obs = observe(packet["frame"], **packet["sensor"])
                snapshot = owner.observe(obs, [1., 0., 0.], available=obs.seconds, speed=0.,
                                         persistent=True, world_error=1.e-6)
                if packet["actual"]:
                    key = Request(snapshot, "stop", 0)
                    tx = owner.begin(key, limit=1)
                    ticket = tx.issue(0., [4])
                    state = "REJECT" if timely else "PASS"
                    tx.settle(ticket, Proof(key.key, state, "fixture"), timely=timely)
                    actual = packet["actual"]["executed"]
                    with self.assertRaises(ValueError):
                        owner.commit(tx, ExecutionReceipt(key, "COMPLETE", actual))
                    owner.commit(tx, ExecutionReceipt(key, "STOP", actual))
