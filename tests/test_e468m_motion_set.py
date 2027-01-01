import unittest

import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import motion_set as ms


class MotionSet(unittest.TestCase):
    def test_objective(self):
        rng = np.random.default_rng(6001)
        x = rng.normal(size=(6, 3))
        hit = rng.integers(2, size=(6, 4, 5)).astype(float)
        target = rng.integers(2, size=(6, 5)).astype(float)

        def obj(b):
            return ms.objective(b, x, hit, target, np.full_like(target, 1/30))
        self.assertLess(check_grad(lambda b: obj(b)[0], lambda b: obj(b)[1],
                                   rng.normal(size=12)), 1e-6)

    def test_truth_tables(self):
        rules = ms.oracle_tables()
        self.assertEqual(rules.shape, (35, 16))
        self.assertTrue((rules[:, 15] & ~rules[:, 0]).all())
        # An almost-even mixture can avoid predicting every single-path event.
        hit = np.eye(4, dtype=bool)[None]
        bound = ms.limits(hit, np.ones((1, 4), int))
        self.assertEqual((bound['single'], bound['hard']), (1, 0))
        self.assertAlmostEqual(bound['brier'], .0625)

    def test_rectangles(self):
        hit = ms.MASKS[[3, 5]].T.astype(bool)
        h = np.array([1, 1, 2])
        y = np.array([[0, 1], [1, 0], [0, 1]])
        kind, cmp, rect = ms.comparisons(h, np.stack([hit]*3), y)
        self.assertEqual(kind.tolist(), [0, 0, 0, 3])
        self.assertEqual(len(rect), 1)
        r = ms.pairing(1-y, cmp, rect)
        self.assertEqual([r['both'], r['swapped'], r['original']], [1, 4, 0])

    def test_unknown_and_constant(self):
        hit = np.array([ms.MASKS[[0, 3, 15, 6]].T]*3, bool)
        label = np.array([[0, 0, 1, 2], [1, 2, 1, 2], [1, 1, 0, 1]])
        keep, weights = ms.weights(hit, label, np.array([0, 0, 1]))
        self.assertEqual(keep.tolist(), [True, False, True])
        np.testing.assert_array_equal(weights, [[0, .5, 0, 0], [0, .25, 0, .25]])
