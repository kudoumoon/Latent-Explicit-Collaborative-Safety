"""Synthetic calibration and single-history controls, no archive access."""
import unittest
import math

import numpy as np

from experiments.E4_67C11_value.ray import (
    HEIGHT, WIDTH, TICKS, VELOCITIES, addresses, angular_depth, features)


STATIC = VELOCITIES.index((0., 0., 0.))


class RayTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[200., 0., 311.5], [0., 200., 179.5], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.clock = np.arange(49)/24
        self.a = np.array([[0., 0., 1.], [.7, 0., .8], [0., 0., 0.]])

    def rays(self, a=None):
        return addresses(self.k, self.pose, self.clock, self.a if a is None else a)

    def test_depth_angle_ignores_strided_offset(self):
        z = self.rays().z
        expected = np.array([math.atan(x) for x in z.flat]).reshape(z.shape)
        buf = np.empty(z.size*3+16)
        for i in range(16):
            view = buf[i:i+z.size*3:3].reshape(z.shape)
            view[:] = z
            np.testing.assert_array_equal(angular_depth(view), expected)
            np.testing.assert_array_equal(angular_depth(view[::-1]), expected[::-1])

    def test_inverse_motion_and_camera(self):
        self.pose[0, :3, 3] = [.20, -.10, .20]
        r = self.rays()
        self.assertEqual(r.row.shape, (3, 4, 9, 13))
        self.assertAlmostEqual(r.z[0, 3, STATIC, 0], .80)
        self.assertEqual(r.col[0, 3, STATIC, 0], 262)
        self.assertEqual(r.row[0, 3, STATIC, 0], 204)
        back = VELOCITIES.index((0., 0., -.8))
        self.assertAlmostEqual(r.z[0, 3, back, 0], 1.+3*.8-.20)
        self.assertAlmostEqual(r.z[0, 1, back, 12], .50+.50*.8)
        self.assertEqual(r.col[0, 3, STATIC, 12], 312)
        self.assertTrue((r.col[~r.visible] == -1).all())
        self.assertFalse(r.visible[2, :, STATIC].any())
        self.pose[0] = np.eye(4)
        self.pose[0, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        yaw = self.rays([1., 0., 0.])
        self.assertAlmostEqual(yaw.z[0, 3, STATIC, 0], 1.)
        self.assertEqual(yaw.col[0, 3, STATIC, 0], 312)

    def test_depth_support_distance_and_end(self):
        d = np.full((49, HEIGHT, WIDTH), 1., dtype=np.float32)
        d[0, 179, 311] = 0.  # Missing neighbour. Centre alone is insufficient.
        d[4, 180, 312] = .5  # Near occluder.
        d[8, 179:182, 311:314] = 2.  # All nine rays reach farther.
        d[12, 180, 312] = 2.  # Only one of the nine reaches farther.
        d[48, 181, 313] = 0.
        v = features(self.rays(self.a[0]), depth_m=d)
        depth = v['depth'].reshape(4, 9, 3, 4)
        self.assertEqual(depth[3, STATIC, 0, 0], .75)
        self.assertAlmostEqual(depth[3, STATIC, 0, 1],
                               (np.tanh(-2.5)+2*np.tanh(5.))/4)
        self.assertEqual(depth[3, STATIC, 0, 3], .25)
        np.testing.assert_array_equal(depth[3, STATIC, 1], [1., 0., 1., 0.])
        self.assertFalse(v['last_depth'].reshape(4, 9, 4)[3, STATIC].any())
        self.assertEqual(v['last_position'].reshape(4, 9, 4)[3, STATIC, 0], 1.)
        d.fill(0.)
        empty = features(self.rays(), depth_m=d)
        self.assertFalse(empty['depth'].any() or empty['last_depth'].any())

    def test_same_location_visual_and_controls(self):
        x = np.zeros((13, 30, 52), dtype=np.float16)
        x[:, 15, 26], x[:, 15, 0] = 2., 1.
        x[-1, 15, 26] = -2.
        h = np.broadcast_to(x[..., None], (*x.shape, 2048))
        z = np.broadcast_to(x[..., None], (*x.shape, 32))
        out = features(self.rays(self.a[0]), H=h, Z=z)
        static = {k: out[k].reshape(4, 9, 3, 4)[3, STATIC]
                  for k in ('H', 'Z', 'shift_H', 'global_H')}
        np.testing.assert_allclose(static['H'][:, 1], [1., 1., .5])
        np.testing.assert_allclose(static['H'][:, 3], -1.)
        np.testing.assert_allclose(static['H'], static['Z'])
        np.testing.assert_allclose(static['global_H'], static['H'])
        np.testing.assert_allclose(static['shift_H'], 1.)
        np.testing.assert_array_equal(out['position'], features(self.rays(self.a[0]))['position'])
        self.assertEqual(h[-1, 15, 26, 0], -2.)

    def test_order_single_action_and_no_depth_gating(self):
        z = np.random.default_rng(1).normal(size=(13, 30, 52, 32))
        rgb = np.zeros((49, HEIGHT, WIDTH, 3), dtype=np.uint8)
        rgb[list(TICKS), 180, 312] = 100
        rgb[1] = 255  # Not a HY anchor.
        d = np.broadcast_to(np.float32(4.), (49, HEIGHT, WIDTH))
        batch = features(self.rays(), Z=z, rgb=rgb, depth_m=d)
        single = features(self.rays(self.a[0]), Z=z, rgb=rgb)
        rgb[1] = 0
        reverse = features(self.rays(self.a[::-1]), Z=z, rgb=rgb, depth_m=d)
        self.assertEqual(set(single), {'Z', 'rgb', 'position', 'last_position'})
        for k, block in batch.items():
            self.assertEqual(block.shape, (3, 144 if k.startswith('last_') else 432))
            self.assertEqual(block.dtype, np.float64)
            np.testing.assert_array_equal(reverse[k][::-1], block)
            if k in single:
                np.testing.assert_allclose(single[k], block[:1], atol=1e-12, rtol=0)
        self.assertFalse(np.array_equal(batch['Z'][0], batch['Z'][1]))
        np.testing.assert_allclose(single['rgb'].reshape(4, 9, 3, 4)[3, STATIC], 1.)
        z.fill(1.)  # Zero direction after spatial centring.
        self.assertFalse(features(self.rays(), Z=z)['Z'].any())

    def test_bad_inputs(self):
        for a in ([], [0., .1, 1.], [0., 0., np.nan]):
            with self.assertRaises(ValueError):
                self.rays(a)
        for k, b in [('depth_m', np.zeros((1, HEIGHT, WIDTH))),
                     ('rgb', np.zeros((49, HEIGHT, WIDTH))),
                     ('Z', np.full((13, 30, 52, 32), np.nan)),
                     ('H', np.zeros((13, 30, 52, 32)))]:
            with self.assertRaises(ValueError):
                features(self.rays(), **{k: b})
        self.pose[4, 0, 0] = -1.
        with self.assertRaises(ValueError):
            self.rays()
        self.pose[4] = np.eye(4)
        self.clock[-1] = 2.01
        with self.assertRaises(ValueError):
            self.rays()
