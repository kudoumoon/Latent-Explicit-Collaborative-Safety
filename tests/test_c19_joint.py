import unittest

import numpy as np

from experiments.E4_67C19_validity import joint as j


class JointTest(unittest.TestCase):
    def test_frontier(self):
        gains = np.array([[0, 4], [2, 1], [1, 1], [2, 0], [1, 1], [3, 0]])
        group = np.repeat([0, 1], 3)
        self.assertEqual(j.frontier(gains, group, 1), [[5, 1], [3, 4], [1, 5]])

    def test_ideal(self):
        xyz = j.ideal_row()
        self.assertEqual(xyz.shape, (832, 3))
        np.testing.assert_allclose(np.linalg.norm(xyz[:, :2]-j.expiry.CAMERA, axis=1), 4.5)
