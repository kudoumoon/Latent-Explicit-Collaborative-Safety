import unittest

import numpy as np

from experiments.E4_67C3_views.pairs import pairs, slots


class ViewTest(unittest.TestCase):
    def test_correspondence(self):
        self.assertEqual(slots(3), [(0, 2), (2, 0)])
        x = dict(K_rgb=np.array([[430., 0, 415.5], [0, 430., 239.5], [0, 0, 1.]]),
                 camera_cv=np.tile(np.eye(4), (13, 1, 1)), depth_m=np.ones((13, 480, 832)))
        x['depth_m'][4, :32, :32] = 2
        x['depth_m'][12, -32:, -32:] = 0
        a = pairs(x, 3)
        self.assertTrue((a[:, [0, -1]] == -1).all())
        self.assertTrue((a[:, 1:-1] == np.arange(1, 389)).all())
