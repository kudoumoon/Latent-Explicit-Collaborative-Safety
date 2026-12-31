import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import material_model, persistent_field as pf, ray_motion


def scene():
    z = np.ones((1, 49, 30, 52))
    action = np.array([[[0., 0., 1.], [1., 0., 0.], [0., 0., 0.], [0., 0., -1.]]])
    return dict(z=z, valid=z > 0, action=action, pose=np.tile(np.eye(4), (1, 49, 1, 1)),
                k=np.array([[[300., 0., 312.], [0., 300., 180.], [0., 0., 1.]]]))


class PersistentField(unittest.TestCase):
    def test_three_frames_and_public_coordinates(self):
        public = scene()
        v = ray_motion.estimate(public)
        point, plane, action, *_ = pf.observations(public)
        for actual, ref in zip((point, plane, action), (v.point, v.plane, v.action)):
            np.testing.assert_array_equal(actual, ref)
        expected = pf.features(public)
        np.testing.assert_array_equal(expected['single'], expected['stable'])
        public['z'][:, [0, 24, 35, 40, 47]] = np.nan
        public['pose'][:, 47] = np.nan
        other = pf.features(public)
        for key, names in pf.NAMES.items():
            self.assertEqual(other[key].shape, (1, 4, len(names)))
            np.testing.assert_array_equal(other[key], expected[key])
        np.testing.assert_array_equal(other['action'][0, 2], 0.)

    def test_stability_and_missingness(self):
        public = scene()
        public['z'][:, 36] += .002
        public['z'][:, 42, 0, 0] = 0.
        public['valid'][:, 42, 0, 0] = False
        public['z'][:, 36, 0, :2] = 1.001
        row = pf.features(public)
        np.testing.assert_allclose(row['stable'][..., -2], 1/1560)
        self.assertTrue(row['single'][0, 0, 1])
        self.assertFalse(row['stable'][0, 0, 1])
        public['z'][:, 36] = 2.
        empty = pf.features(public)
        np.testing.assert_array_equal(empty['single'], row['single'])
        np.testing.assert_array_equal(empty['stable'][..., -1], 1.)
        np.testing.assert_array_equal(empty['stable'][..., :-1], 0.)
        public['valid'][:, 42, 0, 0] = True
        with self.assertRaisesRegex(ValueError, 'depth validity'):
            pf.features(public)

    def test_analytic_sweep_and_half_segments(self):
        rng = np.random.default_rng(6815)
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        action = scene()['action'][0] @ rotation
        plane = rotation.T @ np.diag([1., 0., 1.]) @ rotation
        p = rng.normal(size=(23, 3))
        a, b = pf.distances(p, plane, action)
        zero_motion = torch.zeros(1, 3, len(p), 3, dtype=torch.float64)
        reference = material_model.clearance(torch.tensor(p[None]), zero_motion,
                                             torch.tensor(plane[None]), torch.tensor(action[None]))
        np.testing.assert_allclose(np.minimum(a, b)-pf.RADIUS, reference[0], atol=1.e-12)
        point = np.array([[0., .4, .9]]) @ rotation
        summary = pf.surface(*pf.distances(point, plane, action), np.array([True]))
        self.assertAlmostEqual(summary[0, 0], -.1)
        np.testing.assert_array_equal(summary[0, 6:8], [False, True])
        np.testing.assert_array_equal(summary[2, 4], summary[2, 5])

    def test_visibility_denominator_and_layout(self):
        public = scene()
        probes = np.array([[[0., 0., .5], [0., 0., 1.], [0., 0., 1.5],
                            [2., 0., 1.], [0., 0., -1.]]])
        k = public['k'][0]
        np.testing.assert_allclose(pf.visibility(probes, k, np.ones(1560)), [[.6, .6, .2, .2]])
        np.testing.assert_allclose(pf.visibility(probes, k, np.zeros(1560)), [[.6, 0., 0., 0.]])
        x = pf.features(public)
        public['z'][:] = 0.
        public['valid'][:] = False
        y = pf.features(public)
        self.assertEqual(pf.LAYOUT, (0, 4, 8, 12))
        np.testing.assert_array_equal(x['coverage'][..., pf.LAYOUT], y['coverage'][..., pf.LAYOUT])
        np.testing.assert_array_equal(y['single'][..., -1], 1.)
        np.testing.assert_array_equal(y['coverage'][..., 1::4], 0.)
        self.assertTrue((x['coverage'][0, 3] == 0.).all())

    def test_candidate_order_and_sign_invariance(self):
        public = scene()
        order = [3, 0, 2, 1]
        direct = pf.features(public)
        reverse = pf.features(dict(public, action=public['action'][:, order]))
        for key, values in direct.items():
            np.testing.assert_allclose(values[:, order], reverse[key], atol=1.e-12)
        u = direct['action'][0, :, :3]
        v = public['action'][0]
        k, d = public['k'][0], np.ones(1560)
        np.testing.assert_array_equal(pf.coverage(v, u, np.array([0., 1., 0.]), k, d),
                                      pf.coverage(v, u, np.array([0., -1., 0.]), k, d))
