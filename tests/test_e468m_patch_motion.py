import unittest

import numpy as np

from experiments.E4_68M_relations import patch_motion as patch, ray_motion


Y, X = 15, 26
SITE = Y * 52 + X
RY, RX = np.mgrid[-Y:30-Y, -X:52-X] / 32.
DZ = np.array([.08, -.04, .01])


def scene(tilt=0.):
    # Plane z + tilt*y = 1, shifted along z at each history stamp.
    z = np.ones((1, 49, 30, 52)) / (1. + tilt * RY)
    z[0, ray_motion.TIMES] *= 1. + DZ[:, None, None]
    k = np.array([[[384., 0., 12*X+6], [0., 384., 12*Y+6], [0., 0., 1.]]])
    return dict(z=z, valid=z > 0., k=k, pose=np.tile(np.eye(4), (1, 49, 1, 1)),
                action=np.diag([1., 0., 1.])[None])


def corner(yaw):
    # Two faces meet at the centre ray. At equal distances M8 chooses +x.
    # Impose the tangent-plane equations analytically about (0, 0, 1).
    data = scene()
    slope = np.where(RX < 0., .5, -.5)
    depth = 1. / (1. + slope * RX)
    data['z'][:] = depth
    dx = np.array([-.03, .07, .02])
    theta = yaw * np.array([.15, .03, -.07])
    for t, x, z, angle in zip(ray_motion.TIMES, dx, DZ, theta):
        turn = angle * (slope * (depth - 1.) - depth * RX)
        data['z'][0, t] += (slope * x + z + turn) * depth
    return data, np.stack((dx, np.zeros_like(dx), DZ), axis=-1)


class PatchMotion(unittest.TestCase):
    def test_tilt_uses_3d_normal_and_preserves_sign(self):
        data = scene(.75)
        v = ray_motion.estimate(data)
        normal, valid = patch.raw_normals(v)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1.)
        single, mask = patch.centre(v)
        self.assertTrue(mask.all())
        result = patch.estimate(data, v)
        for motion in [single, *result.motion.values()]:
            self.assertEqual(motion.dtype, np.float64)
            self.assertEqual(motion.shape, v.motion['normal'].shape)
            np.testing.assert_allclose(motion[..., :2], 0., atol=1.e-12)
            np.testing.assert_allclose(motion[..., 2], np.broadcast_to(
                DZ[None, :, None], motion.shape[:-1]), atol=1.e-12)
        self.assertGreater(np.max(np.abs(single - v.motion['normal'])), .01)

    def test_corner_translation_and_first_order_yaw(self):
        for yaw in (False, True):
            data, expected = corner(yaw)
            result = patch.estimate(data, ray_motion.estimate(data))
            for name, rank in [('translation', 2), ('rigid', 3)]:
                self.assertTrue(result.mask[name][0, SITE])
                self.assertEqual(result.rank[name][0, SITE], rank)
                self.assertEqual(result.count[name][0, SITE], 9)
                if not yaw or name == 'rigid':
                    np.testing.assert_allclose(result.motion[name][0, :, SITE], expected,
                                               atol=1.e-12)
            if yaw:
                error = result.motion['translation'][0, :, SITE] - expected
                self.assertGreater(np.max(np.abs(error)), .001)

    def test_wall_tangential_motion_is_unobservable(self):
        data = scene()
        # A sliding infinite wall and a stationary wall have identical depth.
        # Zero x from the minimum norm fit does not identify tangential rest.
        data['z'][:] = 1.
        v = ray_motion.estimate(data)
        out = patch.estimate(data, v)
        for name, rank in [('translation', 1), ('rigid', 2)]:
            self.assertTrue(out.mask[name].all())
            self.assertTrue((out.rank[name] == rank).all())
            self.assertFalse(out.motion[name].any())
            self.assertEqual(out.count[name][0, [0, 1, 51, SITE, -1]].tolist(),
                             [4, 6, 4, 9, 4])

    def test_shared_rows_and_missing_centre(self):
        data = scene()
        for t, y, x in [(24, 1, 0), (36, 1, 1), (42, 0, 51), (48, Y, X)]:
            data['z'][0, t, y, x] = 0.
            data['valid'][0, t, y, x] = False
        v = ray_motion.estimate(data)
        out = patch.estimate(data, v)
        for name in patch.METHODS:
            self.assertEqual(out.count[name][0, 0], 2)
            self.assertFalse(out.mask[name][0, [51, 52, 53, SITE]].any())
            self.assertFalse(out.motion[name][0, :, [51, 52, 53, SITE]].any())
        self.assertTrue(out.mask['translation'][0, 0])
        self.assertFalse(out.mask['rigid'][0, 0])
        self.assertFalse(patch.centre(v)[1][0, [51, 52, 53, SITE]].any())
        self.assertFalse(patch.raw_normals(v)[0][0, SITE].any())

    def test_near_vertical_normal_has_no_usable_direction(self):
        data = scene()
        data['action'][0, 2] = [0., 1., .001]
        v = ray_motion.estimate(data)
        self.assertTrue(v.mask['normal'].all())
        self.assertFalse(patch.centre(v)[1].any())
        out = patch.estimate(data, v)
        for name in patch.METHODS:
            self.assertFalse(out.rank[name].any())
            self.assertFalse(out.mask[name].any())
            self.assertFalse(out.motion[name].any())
