import unittest
import numpy as np

from experiments.E4_67C13_applicability.clock import intervals


class TestClock(unittest.TestCase):
    def test_open_roots(self):
        p = np.array([[0., 0., 0.], [.5, .199, 0.], [.5, 0., .5], [1., 0., 0.],
                      [0., .199, 0.], [.504, .198999, 0.], [.3, 0., 0.], [.5, 0., .4]])
        a = np.zeros(3)
        mask, lo, hi, start, end = intervals(p, a, np.array([1., 0., 0.]))
        np.testing.assert_array_equal(mask, [1, 0, 0, 1, 0, 1, 1, 1])
        np.testing.assert_array_equal(np.flatnonzero(start), [0])
        np.testing.assert_array_equal(np.flatnonzero(end), [3])
        self.assertAlmostEqual(lo[6], .101)
        self.assertAlmostEqual(hi[6], .499)
        self.assertGreater(lo[5], .5)
        self.assertLess(hi[5], 61/120)
        self.assertAlmostEqual(lo[7], .5-np.sqrt(.199**2-.1**2))
        stop, l, r, first, last = intervals(p, a, a)
        np.testing.assert_array_equal(stop, start)
        np.testing.assert_array_equal(stop, first & last)
        self.assertEqual((l[0], r[0]), (0., 1.))

    def test_first_not_deepest(self):
        p = np.array([[.24, .17, 0.], [.8, .01, 0.], [1., .199, 0.]])
        active, lo, *_ = intervals(p, np.zeros(3), np.array([1., 0., 0.]))
        np.testing.assert_array_equal(active, [True, True, False])
        self.assertLess(lo[0], lo[1])
