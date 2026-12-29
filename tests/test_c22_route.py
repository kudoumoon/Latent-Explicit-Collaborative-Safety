import unittest

import numpy as np

from experiments.E4_67C22_segment import route


class MotionSupport(unittest.TestCase):
    def test_newly_reachable_and_quantization(self):
        xy = np.array([[0., 0.], [.047, 0.], [.048, 0.], [.08, 0.]])
        first = np.array([True, False, False, False])
        later = np.array([False, True, True, True])
        v = route.reachable(xy, first, later, .04, .00354)
        np.testing.assert_array_equal(v, [False, True, False, False])
        self.assertFalse(route.reachable(xy, ~later & later, later, .04, .00354).any())

    def test_no_prioritization_at_cost_of_full_coverage(self):
        for focus in ([], [.4], [-.2, .55]):
            chosen = route.plan_columns(np.array([2, 7, 600]), 0, focus, 4)
            self.assertTrue({2, 7, 600}.issubset(chosen))
            self.assertEqual(len(np.unique(chosen)), 4)

    def test_unaffordable(self):
        focus = route.seg.b.THETA[111]
        chosen = route.plan_columns(np.arange(60), 0, [focus], 16)
        self.assertEqual(chosen[0], 111)
        self.assertEqual(len(np.unique(chosen)), 16)
