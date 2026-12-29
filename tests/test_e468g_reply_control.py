import unittest

import numpy as np

from experiments.E4_68G_relations import reply_control as r


class TestReplyControl(unittest.TestCase):
    def test_parent_fold_isolation_and_offsets(self):
        rng = np.random.default_rng(68)
        shape = (12, 2, 8)
        proxy = rng.random((*shape, 3)) < .5
        y = rng.random((*shape, 4)) < .5
        g = np.full(shape[:2], .4)
        offset = np.zeros((*shape, 4))
        offset[..., 1] = np.log(2.)
        first = r.controls(y, proxy, offset, g)
        y[:3] = ~y[:3]
        changed = r.controls(y, proxy, offset, g)
        for key in first:
            np.testing.assert_array_equal(first[key][:3], changed[key][:3])
        rate = y[3:, ..., 1].mean()
        self.assertAlmostEqual(first['frequency_bias'][0, 0, 0, 1], 2*rate/(1.+rate), places=6)
        flag = proxy[3:, ..., 0] == proxy[0, 0, 0, 0]
        self.assertEqual(first['center_geometry'][0, 0, 0, 0], y[3:, ..., 0][flag].mean())

    def test_count_once_per_action_and_score_the_actual_first_patch(self):
        truth = np.zeros((3, 2, 5, 4), bool)
        y = np.ones((3, 2), bool)
        y[0, 0] = False
        center = np.zeros_like(y)
        center[1, 0] = True
        first = np.array([1, 2, 3])
        truth[1, 1, 2, 0] = True
        truth[2, 1, 2, 0] = True
        truth[..., 3] = (y & ~center)[..., None] & ~truth[..., 0]
        pred = np.zeros_like(truth, float)
        result = r.evaluate(truth, y, center, first, [('example', (pred, np.ones_like(y, float)))])
        all_actions = result['actions']['all']
        self.assertEqual(all_actions, dict(actions=6, block=5, block_unhinted_before=4,
                                           block_unhinted_after=3, block_new_hint=1))
        error = result['scores']['example']['residual']
        self.assertEqual(error['all']['first_brier'], .5)
        self.assertAlmostEqual(error['all']['grid_brier'], 18/30)
        self.assertEqual(result['scores']['example']['factorized']['center']['grid_brier'], 0.)
        self.assertEqual(result['same_address']['hit']['different'], 1)
        self.assertEqual(result['same_address']['refute']['different'], 0)

    def test_single_ray_proxy_and_first_address_are_independent_of_labels(self):
        end = np.array([[1., 0., 0.], [0., 0., 1.], [0., 0., 0.]])
        k = np.array([[319., 0., 311.5], [0., 319., 179.5], [0., 0., 1.]])
        depth = np.full((3, 1560), 4.)
        p = 15*52 + 26
        depth[0, p] = .6
        depth[2, p] = .8
        first, proxy = r.center_signals(depth, k, end)
        self.assertEqual(first, p)
        np.testing.assert_array_equal(proxy[1, p], [1, 1, 1])
        self.assertFalse(proxy[2, p].any())
