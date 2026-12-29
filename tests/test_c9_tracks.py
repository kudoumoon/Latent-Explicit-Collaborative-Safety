import unittest

import numpy as np

from experiments.E4_67C9_motion import geometry, tracks


class SourceTrackTest(unittest.TestCase):

    @staticmethod
    def scene():
        d = np.full((49, 360, 624), 4., dtype=np.float32)
        p = np.tile(np.eye(4), (49, 1, 1))
        k = np.array([[400., 0., 311.5], [0., 400., 179.5], [0., 0., 1.]])
        t = np.arange(49)/24
        theta = np.linspace(-.7, .7, 34)
        a = np.column_stack([np.sin(theta), np.zeros(34), np.cos(theta)])
        return d, p, k, t, a

    def check_aggregate(self, args):
        base = geometry.features(*args)
        out = tracks.features(*args)
        for name, scores in tracks.aggregate(out).items():
            np.testing.assert_array_equal(scores, base[name])
        self.assertEqual(out['sites'].dtype, np.dtype('int32'))
        self.assertTrue((out['sites'].sum(axis=0) <= base['sites']).all())
        return out

    def test_empty(self):
        args = self.scene()
        out = self.check_aggregate(args)
        self.assertEqual(out['kinematics'].shape, (0, 20))
        self.assertEqual(out['velocity'].shape, (0, 34))
        self.assertEqual(out['accel'].shape, (0, 34))
        self.assertEqual(out['sites'].shape, (0, 13, 30, 52))
        self.assertTrue(np.isnan(tracks.aggregate(out)['accel']).all())

    def test_late_blip_discarded(self):
        args = self.scene()
        args[0][45:, 120:185, 215:250] = 1.
        self.assertTrue(geometry.features(*args)['sites'].sum() > 0)
        self.assertEqual(len(self.check_aggregate(args)['sites']), 0)

    def test_two_sources_with_missing_anchor(self):
        args = self.scene()
        d, p, k, t, a = args
        for i in range(49):
            u = 70+3*i
            if i != 32:
                d[i, 120:240, u-20:u+20] = 1.
            d[i, 120:240, 624-u-20:624-u+20] = 1.
        # A third disconnected patch appears too late to qualify.
        d[-3:, 120:240, 295:325] = 1.4
        out = self.check_aggregate(args)
        self.assertEqual(out['sites'].shape, (2, 13, 30, 52))
        self.assertTrue((out['sites'][0, :, :, 26:] == 0).all())
        self.assertTrue((out['sites'][1, :, :, :26] == 0).all())
        self.assertEqual(out['sites'][0, 8].sum(), 0)
        self.assertGreater(out['sites'][1, 8].sum(), 0)
        self.assertTrue((out['sites'][:, 0].sum(axis=(1, 2)) > 0).all())
        self.assertTrue((out['sites'][:, :, :, 24:28] == 0).all())
        self.assertGreater(out['kinematics'][0, 2], 0.)
        self.assertLess(out['kinematics'][1, 2], 0.)
        np.testing.assert_array_equal(out['kinematics'][:, 18], [48, 49])
        reverse = tracks.features(d, p, k, t, a[::-1])
        for name in ('velocity', 'accel'):
            np.testing.assert_array_equal(out[name], reverse[name][:, ::-1])
        for name in ('kinematics', 'sites'):
            np.testing.assert_array_equal(out[name], reverse[name])

    def test_duration_and_quadratic_units(self):
        # Six points spanning half a second exactly. x(t) = 1 + 2t + 3t².
        t = np.linspace(0., -.5, 6)
        track = [(ti, [1+2*ti+3*ti**2, 0.], .18) for ti in t]
        tau = np.linspace(0., 1., 121)
        ego = np.zeros((1, len(tau), 2))
        self.assertIsNone(tracks._fit(track[:-1], ego, tau))
        _, row = tracks._fit(track, ego, tau)
        self.assertEqual(len(row), len(tracks.KINEMATICS))
        np.testing.assert_allclose(row[5:11], [1., 0., 2., 0., 6., 0.], atol=1e-12)
        np.testing.assert_allclose(row[12:19], [.18, 0., .5, 6., 0., .5, 6.])

    def test_invalid_history(self):
        args = self.scene()
        args[3][-1] = 1.8
        with self.assertRaises(ValueError):
            tracks.features(*args)
