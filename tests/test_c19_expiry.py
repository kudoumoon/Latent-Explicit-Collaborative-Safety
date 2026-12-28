import unittest

import numpy as np

from wms.arrival_certificate import TimedProof, extremum, piecewise
from experiments.E4_67C19_validity import expiry as e


class ExpiryTest(unittest.TestCase):
    def test_signs(self):
        x = np.array([-.3, .4, .4, .4, 1.4])
        b = np.array([.1, .0, .23, -.18, .2])
        t = np.linspace(0., 1., 100001)[:, None]
        for v in (-.1, 0., .1):
            y, at = extremum(x, b, .8, v)
            expected = (np.hypot(x-.8*t, b)+v*t).min(0)
            np.testing.assert_allclose(y, expected, rtol=0., atol=1e-9)
            self.assertEqual(at[0], 0.)
            self.assertEqual(at[-1], 1.)
            self.assertTrue((piecewise(x, b, .8, v, 4) <= y+1e-10).all())

    def test_longer_does_not_certify_shorter(self):
        margin = .207+.1/6
        self.assertGreater(extremum(.4, .30, .8, -.1)[0], margin)
        self.assertLess(extremum(.4, .30, .4, -.1)[0], margin)

    def test_expiry(self):
        r = TimedProof('source', (0, .8), .1, 0., 1., -.1, .5)
        def ask(t, v=.1, valid=True):
            return r.read((0, .8), t, v, persists=True, no_birth=valid)
        self.assertEqual(ask(.4), 'PASS')
        self.assertEqual(ask(.5), 'UNKNOWN')
        self.assertEqual(ask(.4, None), 'UNKNOWN')
        self.assertEqual(ask(.4, .11), 'UNKNOWN')
        self.assertEqual(ask(.4, valid=False), 'UNKNOWN')
        with self.assertRaises(ValueError):
            r.read((0, .4), 0., .1, persists=True, no_birth=True)

    def test_occupancy(self):
        r = TimedProof('source', (0, .6), .1, 0., 1., .4, -.5)
        self.assertEqual(r.read(r.action, .2, .1, persists=True, no_birth=False), 'REJECT')
        self.assertEqual(r.read(r.action, .2, .1, persists=False, no_birth=True), 'UNKNOWN')
        with self.assertRaises(ValueError):
            TimedProof('x', (0, .6), .1, 0., 1., .5, .5)

    def test_grid_enclosure(self):
        x, _, age, _ = e.masks()
        self.assertGreater(len(x), 20000)
        self.assertTrue((np.diff(age, axis=1) >= -1.e-10).all())
