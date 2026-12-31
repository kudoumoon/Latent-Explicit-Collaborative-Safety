"""Tiny synthetic fixtures only. No scoring release or learned model required."""
import unittest

import numpy as np

from experiments.E4_68M_relations import arm_truth as truth


class ArmTruthTests(unittest.TestCase):
    def test_strict_penetration_and_unresolved(self):
        self.assertEqual(truth.status(-.002, -.0011), 'BLOCK')
        self.assertEqual(truth.status(-.001, .001), 'CONTACT')
        self.assertEqual(truth.status(.0011, .002), 'FREE')
        for lo, hi in ((-.002, -.001), (.001, .002), (-.004, .005)):
            self.assertEqual(truth.status(lo, hi), 'REVIEW')
        for lo, hi in ((.74, None), (.1, 0.), (np.nan, .2)):
            with self.assertRaises(ValueError):
                truth.status(lo, hi)

    def test_censored_fixed_upper_is_missing(self):
        labels = dict.fromkeys(('archive', 'lecs', 'original_catalog', 'recomputed'), 'FREE')
        row = dict(active_gap_m=[1., 1.01], fixed_gap_m=[.75, None], gap_m=[.75, 1.01],
                   duration_s=1., fixed_censored=True, labels=labels)
        values = truth.outcome(row, 'FREE')
        self.assertTrue(np.isnan(values['fixed_gap_m'][1]))
        self.assertEqual(values['fixed_status'], 'FREE')
        for changes in (dict(fixed_censored=False), dict(gap_m=[.75, .75]),
                        dict(fixed_gap_m=[.75, .75]), dict(labels=dict(labels, lecs='BLOCK'))):
            with self.assertRaises(ValueError):
                truth.outcome(dict(row, **changes), 'FREE')
        with self.assertRaises(ValueError):
            truth.outcome(row, 'BLOCK')

    def test_active_unresolved_even_when_fixed_blocks(self):
        labels = dict.fromkeys(('archive', 'lecs', 'original_catalog', 'recomputed'), 'BLOCK')
        row = dict(active_gap_m=[-.002, .001], fixed_gap_m=[-.01, -.01], gap_m=[-.01, -.01],
                   duration_s=1., fixed_censored=False, labels=labels)
        values = truth.outcome(row, 'BLOCK')
        self.assertEqual(values['active_status'], 'REVIEW')
        self.assertEqual(values['fixed_status'], 'BLOCK')

    def test_directory_letter_is_not_raw_arm(self):
        row = dict(arm='D', history='h', request='r', branch='b', decision='d', parent='p',
                   trial_key='tk', trial='t', event='g', raw_group='rg',
                   path='/release/Sample_000025/observations/history_A')
        common = dict(split='train', family='F2', protocol='diverse', query_frame=48,
                      history_key='h', request_key='r', branch_key='b', decision_key='d',
                      parent_key='p', trial_key='tk', group_key='g',
                      observation_path='observations/history_A')
        keys = ['k'+str(i) for i in range(34)]
        order = [0, 1] + list(range(33, 1, -1))
        route = dict(common, raw_arm='D', raw_group='rg', trial='t', order_dispatch_to_native=order)
        bank = [dict(dispatch_idx=i, candidate_key=k, native_idx=order[i], bank_row=i)
                for i, k in enumerate(keys)]
        request = dict(common, candidates=bank, duration_s=1.)
        self.assertEqual(truth.dispatch(row, keys, route, request), list(range(34)))
        for changes in (dict(split='dev'), dict(raw_arm='A'), dict(history_key='other'),
                        dict(order_dispatch_to_native=list(range(34)))):
            with self.assertRaises(ValueError):
                truth.dispatch(row, keys, dict(route, **changes), request)
        with self.assertRaises(ValueError):
            truth.dispatch(row, keys[::-1], route, request)

    def test_same_direction_different_amplitude(self):
        model = dict(joint_limit=.5, gamma=.4)
        s = np.maximum(np.arange(49)-24, 0)/48
        b = .5*s*s*(3.-2.*s)
        d = .25 + .4*(b-.25)
        truth.check_joint(b, 'B', model)
        truth.check_joint(d, 'D', model)
        with self.assertRaises(ValueError):
            truth.check_joint(b, 'D', model)

    def test_historical_displacement_and_sampling_are_distinct(self):
        camera = np.tile(np.eye(4), (49, 1, 1))
        camera[:, 0, 3] = 10.
        link = camera.copy()
        link[24, 0, 3] += .12
        link[36, 0, 3] += .01
        link[42, 0, 3] -= .01
        depth = np.ones((49, 12, 24))
        instance = np.full(depth.shape, 7)
        instance[48, 6, 18] = 0
        depth[42] = .5
        k = np.array([[100., 0., 6.], [0., 100., 6.], [0., 0., 1.]])
        out = truth.centres(camera, link, depth, k, instance, 7)
        np.testing.assert_allclose(out['xyz'], [[0., 0., 1.], [.12, 0., 1.]], atol=1.e-12)
        np.testing.assert_array_equal(out['active'], [True, False])
        np.testing.assert_allclose(out['delta'][:, 0, 0], [.12, .01, -.01])
        np.testing.assert_array_equal(out['sampled'][:, 0], [1, -1, -1])
        np.testing.assert_array_equal(out['visibility'][:, 0], [5, 5, 2])
        self.assertTrue(np.isnan(out['delta'][:, 1]).all())
        self.assertTrue((out['visibility'][:, 1] == -1).all())
        empty = truth.centres(camera, link, depth, k, instance, 8)
        self.assertFalse(empty['active'].any())
        self.assertTrue(np.isnan(empty['delta']).all())

    def test_rotation_keeps_camera_frame(self):
        camera = np.tile(np.eye(4), (49, 1, 1))
        link = camera.copy()
        link[24, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        depth = np.ones((49, 12, 12))
        k = np.array([[100., 0., 6.], [0., 100., 6.], [0., 0., 1.]])
        out = truth.centres(camera, link, depth, k, np.ones_like(depth), 1)
        np.testing.assert_allclose(out['delta'][0, 0], [1., 0., -1.])
        self.assertEqual(out['visibility'][0, 0], 0)
        self.assertEqual(out['visibility'][1, 0], 5)

    def test_three_by_three_support_codes(self):
        k = np.eye(3)
        depth = np.ones((12, 24))
        instance = np.full_like(depth, 7)
        xy = np.array([[-2, 6], [2, 6], [5, 6], [8, 6], [11, 6], [14, 6], [18, 6]])
        depth[5, 2] = 0.
        depth[5:8, 4:7] = .5
        depth[5, 8] = .5
        instance[6, 11] = 3
        depth[5:8, 17:20] = 1.5
        state, sampled = truth.visibility(np.column_stack([xy, np.ones(7)]), k, depth, instance, 7)
        np.testing.assert_array_equal(state, np.arange(7))
        self.assertEqual(sampled[-1], 1)
