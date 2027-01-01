import unittest

import numpy as np

from experiments.E4_68M_relations import group_score as gs


class GroupScore(unittest.TestCase):
    def test_one_component_effect(self):
        pred = np.array([[1], [0], [1], [0]], bool)
        cases = np.array([[0, 1, 0], [2, 3, 0]])
        groups = np.array([1, 1, 2, 2])
        keep = np.zeros(4, bool)
        base = np.zeros_like(pred)
        self.assertTrue(gs.deltas(pred, base, cases, keep, groups)['stable'])
        base[0, 0] = True
        result = gs.deltas(pred, base, cases, keep, groups)
        self.assertEqual(result['net'], 1)
        self.assertFalse(result['stable'])

    def test_mixed_group(self):
        table = np.array([[0, 1, 0, 0, 4], [40, 0, 1, 5, 1]])
        mask = np.array([[1, 1, 1, 0]], bool)
        low = np.array([[[-.01, -.01, .01, np.nan]]])
        high = np.array([[[-.01, -.001, .01, np.nan]]])
        self.assertEqual(gs.group_types(table, np.arange(5), mask, low, high).tolist(),
                         [[1, 1, 1, 1]])

    def test_unique_primary(self):
        pairs = list(gs.comparisons())
        self.assertEqual(len(set(pairs)), len(pairs))
        for name in ('hy_native', 'hy_peak', 'hy_count', 'hy_wrong', 'hy_relation'):
            self.assertIn(('hy_full', name), pairs)
