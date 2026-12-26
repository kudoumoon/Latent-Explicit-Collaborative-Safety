import unittest

import numpy as np

from experiments.E4_67C9_motion import geometry as g


class T1GeometryTest(unittest.TestCase):

    @staticmethod
    def scene():
        d = np.full((49, 360, 624), 4., dtype=np.float32)
        p = np.tile(np.eye(4), (49, 1, 1))
        k = np.array([[400., 0., 311.5], [0., 400., 179.5], [0., 0., 1.]])
        t = np.arange(49)/24
        a = np.array([[.48, 0., 1.], [-.48, 0., 1.], [0., 0., 0.]])
        return d, p, k, t, a

    def test_empty_has_no_motion_score(self):
        args = self.scene()
        args[0].fill(0)
        out = g.features(*args)
        for key in ('velocity', 'accel'):
            self.assertTrue(np.isnan(out[key]).all())
        for key in ('local', 'recent', 'wrong', 'sites', 'global'):
            self.assertFalse(out[key].any())

    def test_static_with_moving_camera(self):
        d, p, k, t, a = self.scene()
        p[:, 2, 3] = .30*(t-2.)
        d[:] = (3.45-p[:, 2, 3])[:, None, None]
        out = g.features(d, p, k, t, a)
        self.assertTrue(out['local'].any())
        self.assertFalse(out['sites'].any())
        self.assertTrue(np.isnan(out['velocity']).all())

    def test_track_and_time_isolation(self):
        d, p, k, t, a = self.scene()
        for i in range(49):
            u = 312 + (i-48)*6
            d[i, 120:240, u-30:u+30] = 1.
        one = g.features(d, p, k, t, a)
        self.assertEqual(one['local'].shape, (3, 200))
        self.assertEqual(one['global'].shape, (200,))
        self.assertEqual(one['sites'].shape, (13, 30, 52))
        self.assertTrue(one['sites'].sum())
        self.assertGreater(one['velocity'][0], one['velocity'][1])
        self.assertGreater(one['accel'][0], one['accel'][1])
        np.testing.assert_array_equal(one['wrong'], one['local'][[1, 0, 2]])
        d[:36] = 0.
        two = g.features(d, p, k, t, a[::-1])
        np.testing.assert_array_equal(one['recent'], two['recent'][::-1])
        self.assertFalse(np.array_equal(one['local'], two['local'][::-1]))
        self.assertFalse(two['sites'][:9].any())

    def test_no_visible_refutation(self):
        d, p, k, t, a = self.scene()
        d.fill(0.)
        d[48, 120:240, 180:240] = 1.
        self.assertFalse(g.features(d, p, k, t, a)['sites'].any())
        t[-1] += .1
        with self.assertRaises(ValueError):
            g.features(d, p, k, t, a)
