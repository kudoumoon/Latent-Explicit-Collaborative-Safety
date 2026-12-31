import unittest

import numpy as np

from experiments.E4_68M_relations import indirect_geometry as geometry


class IndirectGeometryTest(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((49, 30, 52))
        # Grid cell [15,26] is on axis. One cell at 1 m subtends 10 cm.
        self.k = np.array([[120., 0., 318.], [0., 120., 186.], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.action = np.zeros((34, 3))
        self.action[:4] = [[0., 0., .4], [0., 0., 1.2], [0., 0., -1.2], [1., 0., 0.]]

    def read(self):
        values = geometry.features(self.z, self.k, self.pose, self.action)
        self.assertEqual(values.shape, (34, len(geometry.NAMES)))
        self.assertLessEqual(values.shape[1], 48)
        self.assertEqual(values.dtype, np.float64)
        self.assertTrue(np.isfinite(values).all())
        return dict(zip(geometry.NAMES, values.T, strict=True))

    def test_sweep_contact_crossing_away_stop_and_missing(self):
        self.z[-1, 15, 26] = .6
        result = self.read()
        np.testing.assert_allclose(result['current_sweep'][:5], [.5, 1., .25, .25, .25])
        np.testing.assert_allclose(result['current_endpoint'][:3], [.5, .25, .1])
        np.testing.assert_allclose(result['current_approach'][:3], [.25, .75, 0.])
        for name in ('stable_sweep', 'extend_1r_sweep', 'extend_3r_sweep'):
            np.testing.assert_array_equal(result[name], 0.)
        self.assertLess(result['current_measured'][1], result['current_in_view'][1])
        self.assertEqual(result['current_in_view'][4], 0.)

    def test_pose_rotation_translation_and_rounded_cap(self):
        self.z[-1, 15, 26] = 2.
        self.z[0, 15, 26] = 1.
        self.pose[0, :3, :3] = np.diag([-1., 1., -1.])
        self.pose[0, :3, 3] = [0., .4, .2]
        result = self.read()
        # The old point is now (0, .4, -.8), 10 cm past the upper axis end.
        self.assertAlmostEqual(result['all_sweep'][2], 2./3.)
        self.assertLess(result['current_sweep'][2], .5)
        self.assertEqual(result['current_in_view'][2], 0.)
        self.assertGreater(result['ever_in_view'][2], 0.)

    def test_finite_continuation_separate_from_observed_support(self):
        self.z[:, 15:17, 30:32] = 1.
        result = self.read()
        # Nearest x=.4. Extending by .2 just touches, by .6 crosses the centre.
        self.assertAlmostEqual(result['current_sweep'][1], 1./3.)
        self.assertAlmostEqual(result['stable_sweep'][1], 1./3.)
        self.assertAlmostEqual(result['extend_1r_sweep'][1], .5)
        self.assertAlmostEqual(result['extend_3r_sweep'][1], 1.)
        self.z[24, 15:17, 30:32] = 1.1
        changed = self.read()
        self.assertEqual(changed['stable_sweep'][1], 0.)
        self.assertEqual(changed['current_sweep'][1], result['current_sweep'][1])

    def test_foreground_and_coverage_are_distinct(self):
        self.z[:] = .7
        result = self.read()
        self.assertGreater(result['current_in_view'][1], 0.)
        self.assertEqual(result['current_measured'][1], result['current_in_view'][1])
        self.assertGreater(result['current_foreground'][1], 0.)
        self.assertEqual(result['current_foreground'][0], 0.)
        self.assertEqual(result['ever_measured'][2], 0.)

    def test_candidate_order_and_unrelated_actions(self):
        self.z[:, 15:17, 30:32] = 1.
        rng = np.random.default_rng(25)
        self.action[5:, ::2] = rng.normal(size=(29, 2))
        inputs = self.z, self.k, self.pose, self.action
        for a in inputs:
            a.flags.writeable = False
        expected = geometry.features(*inputs)
        order = rng.permutation(34)
        permuted = geometry.features(*inputs[:3], self.action[order])
        np.testing.assert_allclose(permuted, expected[order], atol=1.e-12, rtol=0)
        replaced = self.action.copy()
        replaced[5:] *= 3.
        changed = geometry.features(*inputs[:3], replaced)
        np.testing.assert_allclose(changed[:5], expected[:5], atol=1.e-12, rtol=0)

    def test_invalid_measurements_motion_and_camera_fail(self):
        self.z[-1, 15, 26] = np.nan
        with self.assertRaises(ValueError):
            self.read()
        self.z[-1, 15, 26] = .6
        self.pose[24, 0, 3] = .1
        with self.assertRaises(ValueError):
            self.read()
        self.pose[24, 0, 3] = 0.
        self.action[5, 1] = .1
        with self.assertRaises(ValueError):
            self.read()


if __name__ == '__main__':
    unittest.main()
