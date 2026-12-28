import unittest

import numpy as np

from experiments.E4_67C16_value import gaps


class GapsTest(unittest.TestCase):
    def test_four_addresses_per_action_and_per_bit(self):
        ids = np.array([[5, 4, 3, 2, 1]])
        full = np.zeros((1, 2, 6), bool)
        full[0, 0, 5] = full[0, 1, 2] = True
        plan = np.array([[[1, 5, 3, 2], [5, 4, 1, 3]]])
        bits = np.array([[[0, 1, 0, 0], [0, 0, 0, 0]]], bool)
        out = gaps.queries(ids, full, {'p': plan}, {'p': bits})
        np.testing.assert_array_equal(out['p'], [[True, False]])
        for replacement in (0, 2, 4):
            wrong = plan.copy()
            wrong[0, 0, 1] = replacement
            with self.assertRaises(ValueError):
                gaps.queries(ids, full, {'p': wrong}, {'p': bits})

    def test_a_witness_does_not_resolve_all_decisions(self):
        decisions = np.array(['REJECT', 'UNKNOWN', 'PASS', 'UNKNOWN'])
        physical = np.array(['PENETRATION', 'FREE', 'FREE', 'CONTACT'])
        absent = np.array([False, True, True, True])
        gaps.validate_v3(decisions, physical, absent)
        with self.assertRaises(ValueError):
            gaps.validate_v3(decisions, physical, ~absent)
        with self.assertRaises(ValueError):
            gaps.validate_v3(decisions[::-1], physical, absent)

    def test_pair_multiplicity_and_identity(self):
        y = np.array([['BLOCK', 'FREE'], ['FREE', 'FREE'], ['FREE', 'FREE']])
        g = np.zeros(3, int)
        m = gaps.matched_pairs(np.array([[0, 2], [0, 4]]), y, g)
        self.assertEqual(m.sum(), 1)
        for j in (3, -2, 0):
            with self.assertRaises(ValueError):
                gaps.matched_pairs(np.array([[0, j]]), y, g)
        with self.assertRaises(ValueError):
            gaps.matched_pairs(np.array([[0, 2]]), y, np.arange(3))

    def test_quiet_intersections_and_fixed_zero(self):
        self.assertEqual(len(set(gaps.ALL)), 44)
        z = {k: -np.ones((1, 6)) for k in gaps.ALL}
        z['H'][0, 0] = 0.
        z['Z'][0, 1] = 1.
        z['H_rotate1'][0, 2] = 1.
        z['shift'][0, 3] = 1.
        block = np.array([[1, 1, 1, 1, 1, 0]], bool)
        pc = np.array([[1, 1, 1, 1, 0, 1]], bool)
        a = dict(matched=np.array([[1, 0, 1, 0, 1, 0]], bool), witness=np.zeros_like(pc))
        groups, _ = gaps.cohorts(block, z, {gaps.PC: pc}, a, dict(grid=block, slate_direct=pc,
                                                               none=~block))
        self.assertEqual(groups['pc_missed'].sum(), 3)
        self.assertEqual(groups['matched_grid'].sum(), 3)
        self.assertEqual(groups['both_37'].sum(), 1)
        self.assertEqual(groups['miss_base8'].sum(), 3)
        self.assertEqual(groups['miss_fitted16'].sum(), 2)
        self.assertEqual(groups['miss_all44'].sum(), 1)
        self.assertFalse(groups['miss_all44_pc'].any())

    def test_exclusive_reach_and_untested(self):
        n = np.arange(6)[None, :]
        both = lambda x: np.stack((x, np.zeros_like(x)))
        a = dict(old=both(n < 3), current=both((n == 1) | (n == 3)), moving=both(n == 4),
                 proof=(n < 2)[..., None], proxy=(n < 3)[..., None], grid_proxy=n < 3,
                 current_proxy=n <= 3, rigid=both(n < 5), tested=n < 5,
                 no_patch=n == 2, outside=n == 2, no_positive=n == 2,
                 alternate__index_geo=n == 2, alternate__index_H_1051=n == 2,
                 alternate__index_H_2027=n == 2)
        source, flags = gaps.strata(a, {gaps.PC: n == 0})
        np.testing.assert_array_equal(source, [[1, 3, 1, 2, 4, 0]])
        for j, key in enumerate(('pc_hit', 'slate_unqueried', 'grid_unlisted',
                                 'current_beyond_grid', 'free_only', 'none_untested')):
            np.testing.assert_array_equal(flags[key], n == j)
        with self.assertRaises(ValueError):
            gaps.strata(a, {gaps.PC: n == 2})
