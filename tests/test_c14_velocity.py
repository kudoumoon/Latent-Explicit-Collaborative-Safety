"""Synthetic axial depths and camera poses only."""
import unittest

import numpy as np

from experiments.E4_67C14_relations import velocity as m


def geometry():
    return dict(K_rgb=np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24.,
                depth_m=np.zeros((49, 360, 624), np.float32), actions_m=np.zeros((34, 3)))


def sources(x):
    # Begin each slot at the centre of row 15, column 26.
    ids = (np.arange(12)[:, None]*1560 + 15*52 + 26 + np.arange(12)).ravel()
    t = np.repeat(np.arange(0, 48, 4), 12)
    u = np.tile(318+12*np.arange(12), 12)
    d = x['depth_m'][t, 186, u].astype(float)
    xyz = np.column_stack([(u-318)*d/240., np.zeros(144), d]) + x['camera_cv'][t, :3, 3]
    xyz[d == 0.] = 0.
    return ids, xyz, x['t_s'][t]-2.


class VelocityTest(unittest.TestCase):
    def test_shared_slope_lookup_equals_direct_projection(self):
        x = geometry()
        x['camera_cv'][:, 0, 3] = .1*(x['t_s']-2.)
        x['depth_m'][:] = np.linspace(.7, 3.2, 624, dtype=np.float32)
        _, xyz, time = sources(x)
        inputs = (xyz[:2], time[:2], x['K_rgb'], x['camera_cv'], x['t_s'], x['depth_m'])
        self.assertEqual(m.BANK.shape, (17**2 * 9**2, 4))
        self.assertEqual(len(np.unique(m.BANK, axis=0)), len(m.BANK))
        self.assertFalse(m.BANK[:289, 2:].any())
        shared = m._matches(*inputs, m.BANK)
        direct = m._matches(*inputs, np.stack([m.BANK, m.BANK]))
        for a, b in zip(shared, direct, strict=True):
            t, score, match, lookup = a
            self.assertEqual(t, b[0])
            np.testing.assert_array_equal(score[:, lookup], b[1])
            np.testing.assert_array_equal(match[:, lookup], b[2])

    def test_camera_motion_and_permutation(self):
        x = geometry()
        x['camera_cv'][:, 0, 3] = .2*(x['t_s']-2.)
        for tick in m.TICKS:
            # World motion .4 m/s. The camera also translates at .2 m/s.
            x['depth_m'][tick, 186, 318+tick] = 2.
        data = sources(x)
        out = m.estimate(x, *data)
        self.assertEqual(set(out), {'cv', 'quad', 'support'})
        self.assertEqual(out['support'].shape, (144, 10))
        np.testing.assert_array_equal(out['support'][0, :8], [1, 1, 12, 12, 2, 2, 1, 1])
        for key in ('cv', 'quad'):
            self.assertEqual(out[key].shape, (144, 5, 2))
            np.testing.assert_allclose(out[key][0, :, 0], [.8, .9, 1., 1.1, 1.2])
            np.testing.assert_array_equal(out[key][0, :, 1], 0.)
        x['actions_m'] = np.ones((34, 3))
        x['depth_m'][1::4] = 4.
        idx = np.random.default_rng(909).permutation(144)
        other = m.estimate(x, *(a[idx] for a in data))
        for key, value in out.items():
            self.assertEqual(value.dtype, np.float64)
            np.testing.assert_array_equal(value[idx], other[key])

    def test_accelerated_depth_and_offsets_from_late_anchor(self):
        x = geometry()

        def z(t):
            return 2.+.4*(t+2.)*(t+1.)

        x['depth_m'][:, 186, 318] = z(x['t_s']-2.)
        data = sources(x)
        out = m.estimate(x, *data)
        for j in (0, 6*12, 9*12):
            self.assertEqual(out['support'][j, 1], 1)
            self.assertEqual(out['support'][j, 3], 12)
            self.assertGreater(out['support'][j, 7], out['support'][j, 6])
            np.testing.assert_allclose(out['quad'][j, :, 1], z(np.arange(5)/4.)-z(data[2][j]),
                                       rtol=0., atol=1.e-12)
            np.testing.assert_array_equal(out['quad'][j, :, 0], 0.)
        # The last source's secant to -1 s is 11/15 m/s, between grid
        # velocities. All slots agree within tolerance despite forecast error.
        j = 11*12
        self.assertEqual(out['support'][j, 3], 12)
        predicted = out['quad'][j, :, 1]
        np.testing.assert_allclose(predicted, (m.FUTURE-data[2][j])*(.8+.4*(m.FUTURE+1.)))
        self.assertGreater(abs(predicted[-1]-(z(1.)-z(data[2][j]))), .07)

    def test_no_depth_or_support_is_not_an_observed_static_point(self):
        x = geometry()
        self.assertFalse(any(a.any() for a in m.estimate(x, *sources(x)).values()))
        x['depth_m'][[0, 4, 8], 186, 318] = 2.
        early = m.estimate(x, *sources(x))
        np.testing.assert_array_equal(early['support'][0, :4], [0, 0, 2, 2])
        x['depth_m'][12, 186, 318] = 2.
        extra = m.estimate(x, *sources(x))
        np.testing.assert_array_equal(extra['support'][0, :6], [1, 0, 3, 3, .5, .5])
        self.assertFalse(extra['support'][1].any())
        self.assertFalse(extra['quad'].any())

    def test_plane_has_unidentifiable_horizontal_motion(self):
        x = geometry()
        x['depth_m'][:] = 2.
        out = m.estimate(x, *sources(x))
        self.assertTrue(out['support'][:, :2].all())
        self.assertTrue(out['support'][:, 8:].all())
        self.assertFalse(out['cv'].any())
        self.assertFalse(out['quad'].any())

    def test_invalid_geometry_and_source_binding(self):
        x = geometry()
        ids, xyz, time = sources(x)
        for args in ((dict(x, trial=42), ids, xyz, time),
                     (x, ids[:-1], xyz[:-1], time[:-1]),
                     (x, ids*0, xyz, time), (x, ids, xyz+.01, time),
                     (x, ids, xyz, time+1./24.)):
            with self.assertRaises(ValueError):
                m.estimate(*args)
        x['depth_m'][4, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.estimate(x, ids, xyz, time)
