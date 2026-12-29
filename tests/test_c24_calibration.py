import unittest
import numpy as np
from experiments.E4_67C24_reader.calibrate import fit, alternate, features


class TestReviewValue(unittest.TestCase):
    def test_monotone(self):
        x = np.arange(10.)[:, None]
        a, _ = fit(x, x[:, 0] < 4, True)
        self.assertGreater(a[1], 0.)

    def test_exhaust(self):
        left = np.arange(6.)[None, :]
        right = -left
        can = np.ones_like(left, bool)
        np.testing.assert_array_equal(alternate(left, right, can), [[1, 1, 0, 0, 1, 1]])
        can[:, 1:5] = False
        np.testing.assert_array_equal(alternate(left, right, can), can)

    def test_unselected_does_not_change_features(self):
        idx = np.array([[[3, 2, 1, 0]]])
        z = np.arange(5.)[None, None, :]
        x = features(z[..., 0], z, idx)
        z[..., 4] = -5.
        np.testing.assert_array_equal(x, features(z[..., 0], z, idx))
