import unittest

import numpy as np

from experiments.E4_67C20_data.observe import alignment, compare, depth_delta, grid


class DataOpportunity(unittest.TestCase):
    def test_disjoint(self):
        a = np.ones((1, 360, 624))
        b = a.copy()
        b[0, 3, 35] = 0.
        b[0, 7, 23] = 2.
        self.assertEqual(grid(a).shape, (1, 60, 80))
        self.assertEqual(depth_delta(a, b), dict(validity=[1], depth=[1], grid=[0]))

    def test_off_axis(self):
        a = dict(K_rgb=np.eye(3), camera_cv=np.eye(4), request_cv=np.eye(4), t_s=np.zeros(1))
        b = dict(a, t_s=np.ones(1))
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_suffix(self):
        path = np.tile(np.eye(4), (1, 13, 1, 1))
        short = dict(camera_cv=np.tile(np.eye(4), (25, 1, 1)), request_cv=path.copy(),
                     K_rgb=np.eye(3), **{k: np.zeros(25) for k in ('rgb', 't_s', 'valid', 'depth_m')})
        long = dict(short, camera_cv=np.tile(np.eye(4), (49, 1, 1)), request_cv=path.copy())
        short['request_cv'][0, 3:, 2, 3] = np.linspace(0, 1, 10)
        long['request_cv'][0, :, 2, 3] = np.linspace(0, 1, 13)
        self.assertTrue(alignment(short, long)['aligned'])
        long['request_cv'][0, 6, 2, 3] += .1
        self.assertFalse(alignment(short, long)['aligned'])
