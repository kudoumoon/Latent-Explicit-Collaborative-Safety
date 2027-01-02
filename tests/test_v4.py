import hashlib
import json
from pathlib import Path
import unittest

from scripts.memory_replay import packets
from wms.spatial import Body, EPS, observe
from wms.v4 import Movement, Proof, SpatialMemoryV4, VERSION


GO = Movement((0, 0, 1), (1, 0, 1), 1)
UP = Movement((0, 0, 1), (0, 1, 1), 1)


def point(mem, key="A", x=.5, y=0., t=0., speed=0., source="cam", **kw):
    mem.surface(key, (x, y, 1), source=source, sampled=t, available=kw.get("available", t),
                persistent=kw.get("persistent", True), speed=speed, error=kw.get("error", 0.))


def ball(mem, key="X", x=.5, radius=1., t=0., speed=0., birth=False):
    mem.free_ball(key, (x, 0., 1.), radius, source="certified",
                  sampled=t, available=t, speed=speed, no_birth=not birth)


def query(mem, action=GO, t=0.):
    return mem.query("candidate", action, decision_s=t)


class TestSpatialV4(unittest.TestCase):
    def test_freeze(self):
        for version in ("V3", "V4"):
            cfg = json.loads(Path(f"configs/spatial_memory/{version}.json").read_text())
            for path, digest in cfg["sha256"].items():
                self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest)
        self.assertEqual(cfg["version"], VERSION)

    def test_partial_or_empty(self):
        m = SpatialMemoryV4()
        self.assertEqual(query(m).gaps, ((0., 1.),))
        ball(m, x=0., radius=.75)
        self.assertEqual(query(m).proof.state, "UNKNOWN")
        self.assertEqual(query(m).gaps[-1][1], 1.)
        ball(m, "Y", x=1., radius=.75)
        # After allowing for capsule height the two 75 cm balls leave a gap.
        self.assertEqual(query(m).proof.state, "UNKNOWN")
        self.assertTrue(query(m).gaps[0][0] < .5 < query(m).gaps[0][1])
        m = SpatialMemoryV4()
        ball(m, x=0., radius=.8)
        ball(m, "Y", x=1., radius=.8)
        self.assertEqual(query(m).proof.state, "PASS")
        self.assertFalse(query(m).gaps)
        self.assertEqual(query(m, UP).proof.state, "UNKNOWN")

    def test_touching_intervals_and_endpoint(self):
        # Test the open-interval union independently of the individual solver.
        m = SpatialMemoryV4()
        from wms.v4 import _gaps, _Ball, Support
        radius = 2.
        balls = {k: _Ball((.5, 0., 1.), radius, 0., 0.) for k in ("a", "b")}
        parts = [Support("a", "x", 0, free=(0., .5)), Support("b", "y", 0, free=(.5, 1.))]
        self.assertEqual(_gaps(GO, 0., parts, balls), ((.5, .5),))
        # At t=1 the shrinking radius reaches the endpoint boundary.
        ball(m, x=1., radius=1., speed=1.-(Body.radius+EPS)-Body.half)
        self.assertEqual(query(m).proof.state, "UNKNOWN")

    def test_age_is_since_capture(self):
        m = SpatialMemoryV4()
        point(m, available=2., speed=.1)
        with self.assertRaises(ValueError):
            query(m, t=1.99)
        a = query(m, t=2.)
        self.assertEqual(a.proof.state, "UNKNOWN")
        self.assertIsNotNone(a.supports[0].potential)
        self.assertIsNone(a.supports[0].guaranteed)
        with self.assertRaises(ValueError):
            point(m, "B", t=1.)

    def test_shrinking_empty_volume(self):
        m = SpatialMemoryV4()
        ball(m, speed=.1)
        self.assertEqual(query(m).proof.state, "PASS")
        self.assertEqual(query(m, t=5.).proof.state, "UNKNOWN")
        self.assertEqual(query(m).proof.state, "PASS")

    def test_unbounded_or_no_assumption(self):
        for speed, assumed in ((None, True), (0., False)):
            m = SpatialMemoryV4()
            ball(m, speed=speed, birth=not assumed)
            point(m, speed=speed, persistent=assumed)
            self.assertEqual(query(m).proof.state, "UNKNOWN")

    def test_independent_sources_and_local_refutation(self):
        m = SpatialMemoryV4()
        point(m, "door", x=.3)
        point(m, "wall", x=.7)
        before = query(m)
        self.assertEqual(query(m, UP).proof.state, "UNKNOWN")
        self.assertEqual(query(m), before)
        m.refute("door", previous_source="cam", previous_time=0., source="new",
                 sampled=.1, available=.2)
        a = query(m, t=.2)
        self.assertEqual(a.proof.state, "REJECT")
        self.assertEqual([x.key for x in a.supports], ["wall"])
        self.assertEqual(m.retired[0].reason, "contradiction")

    def test_clock_remeasure_and_refute(self):
        m = SpatialMemoryV4()
        point(m)
        with self.assertRaises(ValueError):
            point(m)
        point(m, t=1., y=.4)
        self.assertEqual(m.retired[-1].reason, "remeasured")
        with self.assertRaises(ValueError):
            m.refute("A", previous_source="cam", previous_time=0., source="new",
                     sampled=2., available=2.)
        with self.assertRaises(ValueError):
            ball(m, "A", t=2.)
        with self.assertRaises(ValueError):
            query(m, t=float("nan"))
        self.assertEqual(query(m, t=1.).proof.state, "UNKNOWN")

    def test_contradiction_is_not_silently_overwritten(self):
        m = SpatialMemoryV4()
        point(m)
        ball(m)
        a = query(m)
        self.assertEqual(a.proof.state, "UNKNOWN")
        self.assertEqual(a.proof.reason, "contradiction")
        m.refute("X", previous_source="certified", previous_time=0., source="new",
                 sampled=.3, available=.3)
        self.assertEqual(query(m, t=.3).proof.state, "REJECT")

    def test_grazing_and_error(self):
        for y, error in ((.199, 0.), (.20, 0.), (.1985, .001)):
            m = SpatialMemoryV4()
            point(m, y=y, error=error)
            a = query(m)
            self.assertEqual(a.proof.state, "UNKNOWN")
            self.assertFalse(a.proof.contact)

    def test_bounded_eviction(self):
        m = SpatialMemoryV4(surfaces=1, volumes=1, archive=1)
        point(m)
        point(m, "B", y=2.)
        ball(m)
        ball(m, "Y", x=2.)
        self.assertEqual([s.key for s in query(m).supports], ["B", "Y"])
        self.assertEqual({r.key for r in m.retired}, {"A", "X"})
        self.assertEqual(query(m).proof.state, "UNKNOWN")

    def test_camera_ingress_and_commit(self):
        m = SpatialMemoryV4()
        for packet in packets():
            obs = observe(packet["frame"], **packet["sensor"])
            out = m.observe(obs, [1., 0., 0.], available=obs.seconds, speed=0.,
                            persistent=True, world_error=1.e-6)
            self.assertGreater(out["added"], 0)
            self.assertLessEqual(out["sampler_payload"], 19520)
            for key, path in packet["candidates"].items():
                a = query(m, Movement(*path, 1.), t=obs.seconds)
                if obs.tick == 1:
                    self.assertEqual(a.proof.state, "UNKNOWN" if key == "short" else "REJECT")
            if packet["actual"]:
                m.commit(**packet["actual"])
                with self.assertRaises(ValueError):
                    m.commit(**packet["actual"])

    def test_types(self):
        for args in (("UNKNOWN", True, None), ("REJECT", False, .3), ("PASS", False, 0.)):
            with self.assertRaises(ValueError):
                Proof("request", args[0], "test", args[1], args[2])

    def test_quarantine_survives_point_eviction_and_refutation(self):
        for speed, persists in ((None, True), (0., False)):
            for reverse in (False, True):
                m = SpatialMemoryV4(surfaces=1)
                if reverse:
                    point(m, speed=speed, persistent=persists)
                    ball(m)
                else:
                    ball(m)
                    point(m, t=.1, speed=speed, persistent=persists)
                a = query(m, t=.1)
                self.assertEqual(a.proof.state, "UNKNOWN")
                self.assertEqual(a.conflicts[0][:2], ("X", "cam"))
                self.assertIsNone(a.supports[-1].free)
                point(m, key="other", x=4., t=.2)
                self.assertEqual(query(m, t=.2).proof.reason, "contradiction")
                ball(m, t=.3)
                self.assertEqual(query(m, t=.3).proof.state, "PASS")

    def test_old_persisting_point_and_locality(self):
        m = SpatialMemoryV4()
        point(m, x=.95, speed=.1)
        ball(m, x=1., radius=.65, t=.2)
        self.assertEqual(query(m, t=.2).proof.reason, "contradiction")
        self.assertFalse(query(m, UP, t=.2).conflicts)
        m.refute("A", previous_source="cam", previous_time=0., source="new",
                 sampled=.3, available=.3)
        self.assertEqual(query(m, t=.3).proof.reason, "contradiction")

    def test_disappearing_surface_can_be_replaced_by_later_volume(self):
        m = SpatialMemoryV4()
        point(m, persistent=False)
        ball(m, t=.1)
        self.assertEqual(query(m, t=.1).proof.state, "PASS")

    def test_camera_observation_quarantines_volume(self):
        m = SpatialMemoryV4(surfaces=1)
        packet = next(packets())
        obs = observe(packet["frame"], **packet["sensor"])
        ball(m, x=.9)
        m.observe(obs, [1., 0., 0.], available=0., speed=None, persistent=False, world_error=.01)
        action = Movement((-.6, 0., 1.), (1., 0., 1.), 1.)
        self.assertTrue(query(m, action).conflicts)
        m.commit(**packet["actual"])
        with self.assertRaises(ValueError):
            query(m, GO, t=0.)
