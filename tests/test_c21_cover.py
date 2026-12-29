import itertools
import unittest

import numpy as np

from experiments.E4_67C21_review import cover
from wms.review_certificate import Raster


class Coverage(unittest.TestCase):
    def test_minimum(self):
        for right in itertools.product(*[range(-1, i+1) for i in range(5)]):
            spans = [(lo, j) for j, lo in enumerate(right) if lo >= 0]
            def valid(seq):
                return all(any(a <= v <= b for v in seq) for a, b in spans)
            actual = cover.stab(np.array(right))
            self.assertTrue(valid(actual))
            if len(actual):
                self.assertFalse(any(valid(q) for q in itertools.combinations(range(5), len(actual)-1)))

    def test_angle_permutation(self):
        theta = np.array([.1, -.4, .0, -.2])
        centers = np.array([[.0, .5], [-.4, .9], [-.5, -.5]])
        raster = Raster.build(centers, theta, .065)
        order = theta.argsort()
        constraint, lost = cover.endpoints(raster, np.ones(3, bool), order)
        self.assertEqual(lost, 1)
        ids = order[cover.stab(constraint)]
        distance = np.zeros(4)
        distance[ids] = 1.5
        np.testing.assert_array_equal(raster.possible(distance), [False, False, True])

    def test_budget(self):
        prices = np.full(64, 10)
        prices[:4] = [0, 6, 4, 9]
        self.assertEqual(cover.opt(prices, np.ones(6), 7), 2)
        self.assertEqual(cover.opt(prices, np.array([2, 1, 0, 0, 0, 0]), 7), 1)
        self.assertEqual(cover.opt(prices, np.ones(6), 9), 3)
        cols = cover.complete(cover.THETA, np.array([4, 410]), 104)
        self.assertTrue({4, 410}.issubset(cols))
        self.assertEqual(len(set(cols)), 104)
