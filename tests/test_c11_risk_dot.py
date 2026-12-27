import unittest
import numpy as np

from experiments.E4_67C11_value.risk_dot import audited


class Dot(unittest.TestCase):
    def test_reversal_large(self):
        x = np.random.default_rng(2431).normal(size=(3, 5, 249))*1e7
        w = np.arange(x.shape[2], dtype=float)
        s, stats = audited(x, w, -.7)
        self.assertTrue(stats['max_ratio'] <= 1.)
        t, _ = audited(x[:, [3, 0, 1, 2, 4]], w, -.7)
        np.testing.assert_array_equal(t, s[:, [3, 0, 1, 2, 4]])

    def test_cancellation(self):
        x = np.array([[[1e16, 1., -1e16], [0., 0., 0.]]])
        s, _ = audited(x, np.ones(3), .25)
        np.testing.assert_array_equal(s, [[1.25, .25]])
        x[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            audited(x, np.ones(3))
