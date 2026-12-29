import unittest

import numpy as np

from experiments.E4_67C9_motion.pixel_cross import apply


class TestOfflinePixelReplay(unittest.TestCase):
    def test_per_source_at_fixed_marks(self):
        x = np.zeros((13, 30, 52, 1))
        x[:, 0, :2, 0] = [2., -2.]
        sites = np.zeros((2, 13, 30, 52), dtype=np.int32)
        sites[0, :, 0, 0] = sites[1, :, 0, 1] = 1
        base, beta, d = np.array([1., -1.]), np.array([.5, 0., 1., 0.]), np.eye(2)
        np.testing.assert_array_equal(apply(x, sites, d, beta, base), [3.5, -2.5])
        np.testing.assert_array_equal(apply(x, sites[:0], d[:0], beta, base), base)
