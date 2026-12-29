from dataclasses import replace
from fractions import Fraction as Q
import unittest

from wms.study.physical import (Body, ClearBox, Knot, Movement, Surface, incompatible,
                                merge, verify)
from wms.study.memory import Feedback, Snapshot, removal_loss


def wall(x, key="p", speed=0, **kwargs):
    r = Surface(key=key, measured=0, available=0, expires=2000, speed=speed,
                xyz=(x, 0, 1000), persistent=True)
    return replace(r, **kwargs)


def free(x, key="f", speed=0, **kwargs):
    r = ClearBox(key=key, measured=0, available=0, expires=2000, speed=speed,
                 lower=(-5000, -2000, 0), upper=(x, 2000, 3000), no_birth=True)
    return replace(r, **kwargs)


def knots(*tx):
    return Movement(tuple(Knot(t, (x, 0, 1000)) for t, x in tx))


FORWARD = knots((500, 0), (1500, 600))
RETURN = knots((500, 0), (1000, 600), (1500, 0))


class SpatialValidity(unittest.TestCase):

    def result(self, *sources, move=FORWARD, whole=False):
        return verify(move, sources, now=500, whole_horizon=whole)

    def test_contact_inequality(self):
        for x in [799, 800, 801]:
            p = self.result(wall(x), free(x))
            self.assertEqual(p.decision, "PASS")
            self.assertEqual(p.covered, ((500, 1500),))
            self.assertEqual(p.witnesses, ())
        self.assertEqual(self.result(wall(798), free(798)).decision, "REJECT")

    def test_tunneling_tangency_and_height(self):
        self.assertEqual(self.result(wall(300)).witnesses, (("p", 1000),))
        a = wall(0, xyz=(300, 199, 1000))
        self.assertEqual(self.result(a).decision, "UNKNOWN")
        above = wall(0, xyz=(300, 0, 1499))
        self.assertEqual(self.result(above).decision, "UNKNOWN")
        self.assertEqual(self.result(replace(above, xyz=(300, 0, 1498))).decision, "REJECT")
        diagonal = Movement((Knot(500, (0, 0, 1000)), Knot(1500, (600, 600, 1000))))
        self.assertEqual(self.result(wall(0, xyz=(300, 300, 1000)), move=diagonal).decision,
                         "REJECT")

    def test_point_lost_before_arrival(self):
        self.assertEqual(self.result(wall(680, speed=60)).decision, "REJECT")
        self.assertEqual(self.result(wall(740, speed=60)).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(0, speed=500)).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(300, expires=650)).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(300, expires=900)).decision, "REJECT")

    def test_clock_and_dynamic_empty(self):
        self.assertEqual(self.result(free(860, speed=60)).decision, "UNKNOWN")
        self.assertEqual(self.result(free(860, speed=60), move=RETURN).decision, "PASS")
        self.assertEqual(self.result(free(860, speed=60), move=RETURN,
                                     whole=True).decision, "UNKNOWN")
        self.assertEqual(self.result(free(829, speed=60, measured=500,
                                          available=500), move=RETURN).decision, "PASS")
        self.assertEqual(self.result(wall(769, speed=60, measured=500,
                                          available=500), move=RETURN).decision, "UNKNOWN")

    def test_complementary_segments_and_expiry(self):
        # Left certifies x <= 300. Right certifies x >= 300.
        left = free(499, "left")
        right = free(1000, "right", lower=(101, -2000, 0))
        self.assertEqual(self.result(left).reason, "incomplete_sweep")
        self.assertEqual(self.result(right).reason, "unproved_start")
        self.assertEqual(self.result(left, right).decision, "PASS")
        self.assertEqual(self.result(replace(left, expires=1000), right).decision, "PASS")
        self.assertEqual(self.result(replace(left, expires=999), right).decision, "UNKNOWN")
        self.assertEqual(self.result(free(2000, expires=500)).covered, ((500, 500),))
        self.assertEqual(self.result(free(500)).covered, ((500, Q(3005, 3)),))
        self.assertEqual(merge([(1, 1), (1, 2), (3, 5)]), ((1, 2), (3, 5)))

    def test_wait_and_unknown_start(self):
        self.assertEqual(self.result(move=RETURN).reason, "unproved_start")
        wait = knots((500, 0), (1000, 0))
        self.assertEqual(self.result(free(250, speed=60), move=wait).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(0), move=wait).decision, "REJECT")
        self.assertEqual(self.result(wall(0, persistent=False)).decision, "UNKNOWN")
        self.assertEqual(self.result(free(999, no_birth=False)).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(0, speed=None)).decision, "UNKNOWN")
        self.assertEqual(self.result(free(799, error=1)).decision, "UNKNOWN")
        self.assertEqual(self.result(wall(798, error=1)).decision, "UNKNOWN")

    def test_conflicts_quarantined(self):
        self.assertTrue(incompatible(wall(400), free(600)))
        self.assertFalse(incompatible(wall(600), free(600)))
        self.assertEqual(self.result(wall(400), free(1000)).reason, "conflict")
        snap, ops = Snapshot(1).advance(500, [wall(400), free(1000)])
        self.assertTrue(snap.quarantined)
        self.assertIn("conflict", [o.operation for o in ops])
        self.assertEqual(snap.read(FORWARD).decision, "UNKNOWN")

    def test_cancel_only_named_source(self):
        old, _ = Snapshot(2).advance(0, [wall(400, "old"), wall(500, "other")])
        for kind in ("occluded", "not_seen", "no_hit"):
            new, _ = old.advance(500, feedback=[Feedback("old", "sensor", kind, 400)])
            self.assertEqual(len(new.read(FORWARD).witnesses), 2)
        new, _ = old.advance(500, feedback=[Feedback("old", "sensor", "withdraw", 400)])
        self.assertEqual(new.read(FORWARD).decision, "REJECT")
        self.assertEqual([item.key for item in new.records], ["other"])
        new, _ = old.advance(500, feedback=[Feedback("old", "sensor", "contradiction", 500)])
        self.assertEqual(new.read(FORWARD).reason, "quarantine")
        self.assertEqual(len(old.records), 2)

    def test_candidate_read_and_retention(self):
        pending = [wall(350, "a"), wall(360, "b"), wall(2000, "c", measured=450, available=500)]
        snapshot, log = Snapshot(1, 1).advance(500, pending, probes=(FORWARD,))
        self.assertEqual([r.key for r in snapshot.records], ["b"])
        self.assertEqual([r.key for r in snapshot.index], ["c"])
        self.assertFalse(hasattr(snapshot.index[0], "xyz"))
        self.assertEqual([r.key for r in log if r.operation == "evict"], ["a", "c"])
        before = repr(snapshot)
        self.assertEqual(snapshot.read(RETURN).decision, "REJECT")
        self.assertEqual(repr(snapshot), before)
        recent, log = Snapshot(1).advance(500, pending)
        self.assertFalse(recent.index)
        self.assertEqual(recent.read(FORWARD).decision, "UNKNOWN")
        self.assertEqual(removal_loss((wall(350),), "p", [FORWARD, RETURN], 500), (0, 1))

    def test_reject_invalid_and_future_inputs(self):
        for invalid in [lambda: wall(200, speed=-1), lambda: free(-5001),
                        lambda: Body(tolerance=200), lambda: knots((0, 1), (0, 2)),
                        lambda: Knot(0, (0., 1, 2)), lambda: self.result(wall(400, available=501)),
                        lambda: self.result(free(450), free(440)), lambda: Snapshot(0),
                        lambda: verify(FORWARD, (), now=499), lambda: self.result(wall(1.0)),
                        lambda: Snapshot(2).advance(400, [wall(200, available=401)])]:
            with self.assertRaises(ValueError):
                invalid()

    def test_late_and_expired(self):
        snap, ops = Snapshot(2).advance(500, [wall(400, available=500, expires=499)])
        self.assertEqual(ops[0].operation, "expired")
        self.assertEqual(snap.read(FORWARD).decision, "UNKNOWN")
        self.assertEqual(self.result(free(5000, speed=None)).unused, (("f", "unknown_speed"),))

    def test_joint_disproof_review_counterexample(self):
        point = wall(2000, error=50)
        boxes = (free(2020, "left"), free(4000, "right", lower=(1980, -2000, 0)))
        self.assertFalse(any(incompatible(point, box) for box in boxes))
        proof = self.result(point, *boxes)
        self.assertEqual(proof.conflicts, (("p", "left", "right"),))
        self.assertEqual(proof.decision, "UNKNOWN")
        before, _ = Snapshot(1).advance(500, (point, *boxes))
        self.assertEqual(before.read(FORWARD, whole_horizon=True).reason, "quarantine")
        # The common face is absent from both open boxes.
        adjacent = (free(2000, "l"), free(4000, "r", lower=(2000, -2000, 0)))
        self.assertFalse(self.result(point, *adjacent).conflicts)
        # Two incompatible time slices must not be treated as simultaneous.
        later = replace(boxes[1], measured=500, available=500)
        older = replace(boxes[0], speed=100)
        self.assertFalse(self.result(replace(point, speed=100), older, later).conflicts)

    def test_measurement_now_can_refute_without_forecast(self):
        empty = free(1000)
        for now in (wall(0, measured=500, available=500, speed=None),
                    wall(0, measured=500, available=500, persistent=False)):
            self.assertTrue(incompatible(now, empty))
            self.assertEqual(self.result(empty, now).reason, "conflict")
            state, _ = Snapshot(3).advance(0, [empty])
            new, _ = state.advance(500, [now])
            self.assertEqual(new.read(FORWARD).reason, "quarantine")
            self.assertNotIn(now, new.records)
        old = wall(0)
        instant = free(600, measured=500, available=500, no_birth=False)
        self.assertTrue(incompatible(old, instant))
        self.assertEqual(self.result(old, instant).reason, "conflict")
