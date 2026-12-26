import unittest
import numpy as np

from experiments.E4_67C9_motion.third import difference


class ThirdGeometryTest(unittest.TestCase):
    def test_diagonal_and_row_effect_cancel(self):
        g = np.arange(3)
        h, k = np.array([0, 2, 1]), np.array([1, 0, 2])
        rect = (g, g, h, k, g+4, g+8)
        x = np.zeros((3, 3, 3, 34))
        x[:, g, g] = 90.
        x[:, g] += g[:, None, None]
        np.testing.assert_array_equal(difference(x, rect), np.zeros((2, 3)))
        x[g, 3-h-k, h, g+4] += 7.
        np.testing.assert_array_equal(difference(x, rect), [[7., 7., 7.], [0., 0., 0.]])
