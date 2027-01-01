import unittest

import numpy as np

from wms import track_certificate as t


class TrackTests(unittest.TestCase):
    def disk(self, y):
        return t.Disk(np.array([0., y]), .016, 1e-7)

    def test_circle(self):
        for r in (.008, .016, .04):
            u = np.linspace(-.45, .55, 6)
            center = np.array([.3, .5])
            p = center+r*np.column_stack((np.sin(u), np.cos(u)))
            p[1::2, 0] += t.ERROR
            fit = t.fit(p)
            self.assertLessEqual(np.linalg.norm(fit.center-center), fit.error)
            self.assertLessEqual(abs(fit.radius-r), fit.error+t.ERROR)
        self.assertIsNone(t.fit(p[:2]))
        self.assertIsNone(t.fit(np.zeros((4, 2))))

    def test_whole_suffix(self):
        # Same old scan. At t=.5 either still, approaching, or moving away.
        for y, state in [(.816, 'PASS'), (.766, 'REJECT'), (.866, 'PASS')]:
            proof = t.certify([self.disk(.816)], [self.disk(y)], np.array([[0., y]]),
                              .004, np.array([0., .6]), .5, .625, 0.)
            self.assertEqual(proof['state'], state)
            self.assertEqual(proof['contact'], y == .816)

    def test_unseen_and_unpaired(self):
        p = [self.disk(.816)]
        cells = np.array([[0., .816]])
        for old, left, mode in [([], cells, 0.), (p, cells, 'speed'), (p, cells, .02),
                                (p, np.vstack((cells, [0., .567])), 0.)]:
            result = t.certify(old, p, left, .004, np.array([0., .6]), .5, .625, mode)
            self.assertEqual(result['state'], 'UNKNOWN')

    def test_acceleration_bound(self):
        old, now = self.disk(.82), self.disk(.815)
        # Acceleration -.04 m/s^2, initial velocity zero.
        lo, hi = t.gap_interval(now, old, np.array([0., .6]), .5, .625, .04)
        self.assertLessEqual(lo, -.016)
        self.assertGreaterEqual(hi, -.016)
        self.assertIsNone(t.partner(now, [old, old], .5))
        with self.assertRaises(ValueError):
            t.gap_interval(now, old, np.array([0., .6]), .65, .625, .04)
