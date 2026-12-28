import unittest
import numpy as np

from wms.segment_certificate import brake_bound, live_cells, resolve, select_boundary, sweep


class Segment(unittest.TestCase):
    def test_braking_enclosure(self):
        x = np.linspace(-.08, .9, 100)
        b = np.linspace(0., .3, 100)
        for v in (.4, .6, .8):
            for q in (.25, .5, .75):
                t = np.linspace(0., 1., 4001)
                u = np.clip(t-q, 0., .25)
                travel = v*(np.minimum(t, q)+u-2*u*u)
                gap = np.hypot(x[:, None]-travel, b[:, None])-.1*t
                bound = brake_bound(x, b, v, q, .1)
                self.assertTrue((bound <= gap.min(1)+1.e-12).all())
                self.assertLess(np.max(gap.min(1)-bound), .0035)

    def test_absolute_clock(self):
        x = np.array([.8])
        b = np.array([.26])
        self.assertTrue(live_cells(x, b, .8, .21, .1, 0., .75)[0])
        self.assertFalse(live_cells(x, b, .8, .21, .1, .75, .75)[0])
        self.assertAlmostEqual(sweep(x, b, .8, -.1, .5, 1.)[0], .16)
        with self.assertRaises(ValueError):
            live_cells(x, b, .8, .21, .1, .8, .75)

    def test_non_monotone(self):
        f = np.array([[True, False, True], [False]*3])
        ticks = np.array([.25, .5, .75])
        np.testing.assert_array_equal(select_boundary(f, ticks, 'latest'), [.75, -1.])
        np.testing.assert_array_equal(select_boundary(f, ticks, 'earliest'), [.25, -1.])
        np.testing.assert_array_equal(select_boundary(f, ticks, .5), [-1., -1.])

    def test_unknown_and_unrequested(self):
        self.assertEqual(resolve('UNKNOWN', .625, 'UNKNOWN'), ('UNKNOWN', .625))
        self.assertEqual(resolve('UNKNOWN', .625, 'PASS'), ('PASS', 1.))
        with self.assertRaises(ValueError):
            resolve('UNKNOWN', -1., 'PASS')
