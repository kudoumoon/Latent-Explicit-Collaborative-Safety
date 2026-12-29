"""Arithmetic tests for gap-only interventions."""
import json
import unittest

import numpy as np

from experiments.E4_67C8F_sources.gap import exchange, variants


def fixture():
    h = np.zeros((780, 8))
    d = np.zeros((34, len(h), 8), dtype=np.int16)
    d[:, :4, 1] = 2
    d[1] = 0
    d[20, :4, :2] = [[2, 0], [1, 1], [2, 0], [2, 0]]
    state = dict(h=h, d=d, bias=np.zeros(34), cam=np.zeros_like(h))
    return state, dict(state, h=h.copy()), np.zeros(len(h), bool)


class Gap(unittest.TestCase):
    def test_shift_only_gap(self):
        old, _, _ = fixture()
        h = old['h']
        h[0, :3] = [3., 9., 7.]
        h[13, :3] = [2., 0., 1.]
        h[390, :3] = [1., 2., 3.]
        v = variants(h)
        np.testing.assert_equal(v['anchor'][0, :3], [3., 3., 7.])
        np.testing.assert_equal(v['midpoint'][0, :3], [6., 6., 7.])
        np.testing.assert_equal(v['shift_gap'][0, :3], [3., 1., 7.])
        self.assertEqual(v['shift_gap'][13, 1], 8.)
        self.assertEqual(v['shift_gap'][403, 1], 1.)
        np.testing.assert_equal(h[0, :3], [3., 9., 7.])
        h[0, 4] = 1.
        with self.assertRaises(ValueError):
            variants(h)

    def test_restore_only_gap_with_two_query_constraints(self):
        old, new, support = fixture()
        support[0] = True
        # Address 1 has the right a projection but the wrong b projection.
        new['h'][:4, 1] = np.log([2., 3., 4., 5.])
        result = exchange(old, new, [6, 20], support)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result['matched_n'], result['unmatched']), (1, 0))
        self.assertEqual(result['support']['q2'], [1, 0])
        self.assertEqual(result['control']['q2'], [1, 0])
        np.testing.assert_allclose(result['delta'], result['all']['drop'])
        np.testing.assert_allclose(result['matched']['drop'], [np.log(14/13), 0])
        np.testing.assert_allclose(result['control']['drop'], [np.log(14/11), 0])
        self.assertEqual(new['h'][0, 1], np.log(2.))

    def test_no_matching_slot_and_invariant_shared_offset(self):
        old, new, support = fixture()
        support[:4] = True
        old['d'][0, 390, 1] = 2
        new['h'][:4, :2] = 2.
        result = exchange(old, new, [0], support)
        self.assertEqual(result['unmatched'], 4)
        self.assertIsNone(result['matched'])
        self.assertIsNone(result['control'])
        self.assertGreater(result['delta'][0], 0.)
        np.testing.assert_allclose(result['support']['drop'], 0.)

    def test_distinct_controls_and_no_cross_history_drift(self):
        old, new, support = fixture()
        support[0:3] = True
        result = exchange(old, new, [0], support)
        self.assertEqual((result['matched_n'], result['unmatched']), (1, 2))
        new['bias'] = new['bias']+1.
        with self.assertRaises(ValueError):
            exchange(old, new, [0], support)
