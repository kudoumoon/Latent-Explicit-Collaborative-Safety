from itertools import product
import math
import unittest

import numpy as np

from wms.evidence_lifetime import Ledger, Movement, _window
from wms.spatial import Body, EPS, distances


PATH = Movement((0, 0, 1), (1, 0, 1), 1.)


def point(xyz, speed=0., persistent=True, error=0., decision=0., motion=PATH):
    ledger = Ledger(1, 0)
    ledger.point('p', xyz, source='rgbd/4', observed_s=0., speed_mps=speed,
                 persistent=persistent, error_m=error)
    return ledger.query(motion, decision_s=decision)[0]


class LifetimeTests(unittest.TestCase):
    def test_static_against_sweep_and_dense_time(self):
        path = np.array([PATH.start, PATH.end])
        points = np.array([[.3, .04, 1.4], [-.02, .1, 1.], [1.03, 0., .61],
                           [.7, 0., 2.], [.45, .201, 1.], [.8, .13, .8]])
        gaps = distances(points, path, Body.half) - Body.radius
        grid = (np.arange(10000) + .5) / 10000
        for xyz, gap in zip(points, gaps):
            row = point(xyz)
            self.assertEqual(row.guaranteed is not None, gap < -EPS)
            x, y, z = xyz
            d = np.sqrt((x-grid)**2 + y*y + max(0., abs(z-1)-.3)**2)
            for window in (row.guaranteed, row.potential):
                if window is None:
                    self.assertFalse((d < .199).any())
                else:
                    lo, hi = window
                    np.testing.assert_array_equal((lo < grid) & (grid < hi), d < .199)

    def test_strict_roots_against_integer_arithmetic(self):
        # Include changing signs of radius, zero duration displacement,
        # tangencies and both branches of the equal-speed case.
        for x, y, dx, r, dr in product(range(-3, 4), range(2), range(-3, 4),
                                      range(-1, 4), range(-3, 4)):
            args = (x, y, 0, dx, 0, r, dr, 1.)
            proof = _window(*args)
            proposal = _window(*args, outer=True)
            for i in range(1, 16):
                radius = 16*r + i*dr
                strict = radius > 0 and (16*x+i*dx)**2 + (16*y)**2 < radius**2
                if proof and proof[0] < i/16 < proof[1]:
                    self.assertTrue(strict, (args, proof, i))
                if strict:
                    self.assertTrue(proposal and proposal[0] < i/16 < proposal[1],
                                    (args, proposal, i))

    def test_contact_and_tangent(self):
        for lateral in (Body.radius-EPS, Body.radius, Body.radius+EPS):
            self.assertIsNone(point((.5, lateral, 1.)).guaranteed)
        self.assertIsNone(point((.5, .199, 1.)).potential)
        self.assertIsNotNone(point((.5, math.nextafter(.199, 0.), 1.)).guaranteed)

    def test_uncertainty_includes_age_and_arrival(self):
        row = point((.5, 0, 1), speed=.1, decision=.5, error=.01)
        for actual, expected in zip(row.guaranteed, ((.5-.139)/.9, (.5+.139)/1.1)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(row.potential, ((.5-.259)/1.1, (.5+.259)/.9)):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(point((.5, 0, 1), speed=.1, decision=2.).guaranteed)

    def test_equal_and_faster_bounds_including_stop(self):
        for speed in (1., 2.):
            row = point((0., 0., 1.), speed=speed)
            self.assertAlmostEqual(row.guaranteed[1], .199/(1.+speed))
            self.assertAlmostEqual(point((.7, 0., 1.), speed=speed).potential[0],
                                   (.7-.199)/(1.+speed))
        stop = Movement(PATH.start, PATH.start, 2)
        row = point((0., 0., 1.), speed=.2, motion=stop)
        self.assertAlmostEqual(row.guaranteed[1], .199/.2)
        self.assertEqual(row.potential, (0., 2.))

    def test_unknowns_prove_nothing(self):
        for row in (point((.5, 0, 1), speed=None), point((.5, 0, 1), persistent=False)):
            self.assertIsNone(row.guaranteed)
            self.assertIsNotNone(row.potential)
            self.assertIsNone(row.free)
        self.assertEqual(Ledger(1, 0).query(PATH, decision_s=0.), ())

    def test_verified_free_volume(self):
        ledger = Ledger(4, 0)
        for key, radius, speed, no_birth in (
                ('verified', .85, .1, True), ('small', .49, 0., True),
                ('births', 2., 0., False), ('unbounded', 2., None, True)):
            ledger.free_ball(key, (.5, 0, 1.1), radius, source='volume',
                             observed_s=0., speed_mps=speed, no_birth=no_birth)
        first, *unsupported = ledger.query(PATH, decision_s=1.)
        lo, hi = first.free
        for t in (lo, hi):
            self.assertAlmostEqual(math.hypot(.5-t, .4) + .201 + .1*(1+t), .85)
        self.assertTrue(all(r.free is None for r in unsupported))
        self.assertIsNone(ledger.query(PATH, decision_s=3.)[0].free)

    def test_provenance_and_read_only(self):
        ledger = Ledger(1, 1)
        xyz = [.5, 0, 1]
        ledger.point('a', xyz, source='frame4', observed_s=4., speed_mps=0., persistent=True)
        xyz[0] = 2.
        # No valid new measurement in frame 5. Reorder queries.
        row, = ledger.query(PATH, decision_s=5.)
        self.assertIsNotNone(row.guaranteed)
        ledger.query(Movement(PATH.end, PATH.start, 1.), decision_s=6.)
        self.assertEqual((row,), ledger.query(PATH, decision_s=5.))
        self.assertEqual((row.source, row.observed_s), ('frame4', 4.))
        ledger.invalidate('a', source='frame7', observed_s=7.)
        self.assertFalse(ledger.query(PATH, decision_s=7.))
        self.assertEqual(ledger.retired[0].reason, 'contradiction')
        self.assertEqual(ledger.retired[0].retired_by, 'frame7')
        self.assertFalse(hasattr(ledger.retired[0], 'xyz'))
        for key in ('b', 'c', 'c'):
            ledger.point(key, xyz, source='frame8', observed_s=8., speed_mps=0., persistent=True)
            self.assertEqual(len(ledger.retired), 1)
            if ledger.retired[0].key == 'b':
                self.assertEqual(ledger.retired[0].reason, 'capacity')
        self.assertEqual(ledger.retired[0].reason, 'remeasured')
        self.assertEqual([r.key for r in ledger.query(PATH, decision_s=9.)], ['c'])

    def test_reject_future_and_invalid_inputs(self):
        ledger = Ledger(1, 0)
        ledger.point('p', PATH.end, source='frame8', observed_s=8., speed_mps=0., persistent=True)
        with self.assertRaises(ValueError):
            ledger.query(PATH, decision_s=7.)
        with self.assertRaises(ValueError):
            ledger.invalidate('p', observed_s=7., source='frame7')
        with self.assertRaises(ValueError):
            Movement(PATH.start, (0., 0., 2.), 1.)
        for speed in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                point(PATH.end, speed=speed)
