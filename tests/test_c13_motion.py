"""Synthetic current points and past depths. No benchmark inputs or labels."""
import unittest

import numpy as np

from experiments.E4_67C13_applicability import motion as m


def geometry():
    actions = np.zeros((34, 3))
    actions[:, 2] = np.arange(34) / 20
    return dict(K_rgb=np.array([[238., 0., 315.], [0., 238., 183.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24,
                depth_m=np.zeros((49, 360, 624), np.float32), actions_m=actions)


def track(geo, x, velocity):
    for tick in (48, *m.TICKS):
        lag = (48 - tick) / 24
        before = x - lag*velocity - geo['camera_cv'][tick, 0, 3]
        geo['depth_m'][tick, 183, round(315 + 238*before)] = 1.


def feature(result, name, interval=0, action=20):
    if name in m.STATIC:
        return result['static'][action, len(m.STATIC)*interval + m.STATIC.index(name)]
    return result['velocity'][action, len(m.VELOCITY)*interval + m.VELOCITY.index(name)]


class MotionTests(unittest.TestCase):
    def test_ego_compensation_and_source_ids(self):
        geo = geometry()
        geo['camera_cv'][:, 0, 3] = np.linspace(-.4, 0., 49)
        track(geo, 0., 0.)
        est = m.estimates(geo)
        i = 30*80 + 40
        np.testing.assert_array_equal(est['uv'][i], [315, 183])
        np.testing.assert_array_equal(est['xyz'][i], [0., 0., 1.])
        np.testing.assert_array_equal(est['velocity'][i], [0., 0., 0.])
        self.assertEqual(est['in_scope'].sum(), 1)
        self.assertTrue(est['known'][i])
        self.assertEqual(est['support'][i], 4)
        self.assertFalse(est['ambiguous'][i])
        self.assertEqual(est['fit'][i], 1.)
        self.assertEqual(est['static_fit'][i], 1.)

    def test_same_now_different_history_and_intervals(self):
        geo = geometry()
        track(geo, 0., 0.)
        still = m.motion(geo)
        geo['depth_m'][:-1] = 0
        track(geo, 0., .8)
        away = m.motion(geo)
        np.testing.assert_array_equal(still['static'], away['static'])
        self.assertGreater(feature(still, 'both'), 0)
        self.assertEqual(feature(away, 'both'), 0)
        self.assertGreater(feature(away, 'leave'), 0)
        self.assertEqual(feature(away, 'leave', 3), 0)
        self.assertGreater(feature(away, 'leave', 4), 0)
        self.assertGreater(feature(away, 'gain_at_lost_hits'), 0)
        self.assertEqual(feature(away, 'leave', action=10), 0)

    def test_entering_motion_and_action_invariance(self):
        geo = geometry()
        track(geo, .5, -.6)
        est = m.estimates(geo)
        np.testing.assert_array_equal(est['velocity'][30*80+57], [-.6, 0., 0.])
        result = m.motion(geo)
        self.assertEqual(feature(result, 'hits'), 0)
        self.assertGreater(feature(result, 'enter'), 0)
        self.assertGreater(feature(result, 'moving_hits'), 0)
        perm = np.random.default_rng(109).permutation(34)
        reverse = m.motion(dict(geo, actions_m=geo['actions_m'][perm]))
        one = m.motion(dict(geo, actions_m=geo['actions_m'][20:21]))
        for key, width in [('static', 15), ('velocity', 70)]:
            self.assertEqual(result[key].shape, (34, width))
            self.assertFalse(result[key][0].any())
            self.assertEqual(result[key][perm].tobytes(), reverse[key].tobytes())
            self.assertEqual(result[key][20].tobytes(), one[key].tobytes())

    def test_missing_and_single_match(self):
        geo = geometry()
        self.assertFalse(any(a.any() for a in m.motion(geo).values()))
        geo['depth_m'][[48, 42], 183, 315] = 1.
        result = m.motion(geo)
        self.assertGreater(feature(result, 'hits'), 0.)
        self.assertGreater(feature(result, 'unresolved_static_hits'), 0.)
        self.assertEqual(feature(result, 'leave'), 0.)
        self.assertEqual(feature(result, 'both'), 0.)
        self.assertFalse(m.estimates(geo)['known'].any())

    def test_tangent_motion_on_plane_ambiguous(self):
        geo = geometry()
        geo['depth_m'][:] = .5
        est = m.estimates(geo)
        self.assertEqual(est['in_scope'].sum(), 4800)
        self.assertTrue(est['ambiguous'].all())
        self.assertTrue(est['known'].all())
        self.assertFalse(est['velocity'].any())

    def test_caps_relative_speed_and_start(self):
        xyz = np.array([[0., .42, .35], [0., 0., .35], [.1, 0., .125]])
        v = np.array([[0., 0., 0.], [0., 0., 1.], [0., 0., 0.]])
        d = m.distances(xyz, v, np.array([0., 0., 1.]))
        np.testing.assert_allclose(d[0], [.12, .35, .1], atol=1e-14)
        np.testing.assert_allclose(d[:, 1], .35)
        self.assertAlmostEqual(d[1, 0], np.hypot(.12, .1))
        geo = geometry()
        geo['depth_m'][48, 183, 315] = .2
        self.assertFalse(m.motion(geo)['static'].any())

    def test_rejects_invalid_observations(self):
        geo = geometry()
        for change in [dict(trial=1), dict(t_s=geo['t_s'][::-1]),
                       dict(actions_m=np.ones((1, 3))), dict(depth_m=geo['depth_m'][:-1])]:
            with self.assertRaises(ValueError):
                m.motion(dict(geo, **change))
        geo['depth_m'][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.motion(geo)
