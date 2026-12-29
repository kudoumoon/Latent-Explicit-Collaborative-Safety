"""Deterministic arithmetic fixtures for C8-B. No fitted or research data."""
import unittest

import numpy as np

from experiments.E4_67C8B_sources.measure import (
    agrees, expected_swap, gap, mass_path, matching, overlap, split_terms, swap_result,
)


class TestSources(unittest.TestCase):
    def test_equal_totals_nonzero_atoms(self):
        z = np.log([[[1., 2.], [2., 3.]], [[2., 1.], [3., 2.]]])
        _, c = mass_path(z)
        agrees(c, [[1/3, -1/3], [1/5, -1/5]])

    def test_logsumexp_and_swap(self):
        u0 = np.array([[[1., 4., 3.], [5., 1., 2.]], [[4., 2., 1.], [3., 2., 5.]]])
        z = np.log(u0) + 800.
        u, c = mass_path(z)
        base = np.log(u0.sum(2)) + 800.
        agrees(c.sum(1), base[1] - base[0])
        new = u0.copy()
        new[:, :, 0] = u0[::-1, :, 0]
        result = expected_swap(u, base, np.array([True, False, False]))
        agrees(result, np.log(new.sum(2)) + 800.)
        self.assertFalse(np.allclose(result[0] - base[0], c[:, 0]))

    def test_shared_domain_not_shared_positive_sources(self):
        z = np.log([[[1., 1.], [1., 1.]], [[2., 1.], [1., 2.]]])
        _, c = mass_path(z)
        d = overlap(c.clip(min=0), np.array([True, False]))
        self.assertEqual(d['ratio'], 0.)
        self.assertFalse(d['same_unique_peak'])

    def test_zero_mass_and_ties(self):
        s = np.array([True, False])
        self.assertIsNone(overlap(np.array([[0., 0.], [1., 2.]]), s)['ratio'])
        q = overlap(np.array([[1., 1.], [3., 1.]]), s)
        self.assertIsNone(q['same_unique_peak'])
        self.assertEqual(q['ratio'], .75)
        self.assertEqual(q['in_support'], .5)

    def test_missing_and_structural_zero(self):
        n = -np.inf
        u, c = mass_path([[[0., n], [n, 0.]], [[1., n], [n, 2.]]])
        s = np.array([True, False])
        p = split_terms(c, np.eye(2, dtype=bool), s)
        agrees(p['support']['net'], [1., 0.])
        agrees(p['single_other']['net'], [0., 2.])
        agrees(expected_swap(u, np.array([[0., 0.], [1., 2.]]), s), [[1., 0.], [0., 2.]])

    def test_stop_on_nonmatching_masks(self):
        with self.assertRaises(ValueError):
            mass_path([[[0.], [1.]], [[0.], [-np.inf]]])
        with self.assertRaises(ValueError):
            mass_path([[[0.], [1.]], [[0.], [np.nan]]])

    def test_matching_respects_slots_reach_and_exclusion(self):
        d = np.zeros((2, 391, 8))
        d[:, [0, 1, 2, 3, 390], 0] = 1
        d[0, 4, 0] = 1
        s = np.isin(np.arange(391), [0, 1, 4, 390])
        x, y, r = matching(s, s | (np.arange(391) == 3), d, np.arange(391.))
        self.assertEqual((x.tolist(), y.tolist()), ([1], [2]))
        self.assertEqual((r['matched'], r['missing']), (1, 3))
        agrees(r['mean'], [0., 0., 1/3])

    def test_missing_control_does_not_relax(self):
        d = np.ones((2, 1, 8))
        s = np.array([True])
        x, y, r = matching(s, s, d, np.ones(1))
        self.assertEqual(len(x) + len(y), 0)
        self.assertIsNone(r['mean'])
        agrees(gap(np.zeros((2, 8)), np.zeros((2, 8))), [0., 0.])

    def test_signs_and_alarm_crossing(self):
        r = swap_result(np.array([[-1., -1.], [1., 1.]]), np.array([[0., -2.], [-1., 2.]]))
        self.assertEqual(r['flips'], [[1, 0], [-1, 0]])
        self.assertEqual(r['insert'], [1., -1.])
        self.assertEqual(r['remove'], [2., -1.])
