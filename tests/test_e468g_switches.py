import unittest

import numpy as np

from experiments.E4_68G_relations import switches as sw


class TestSameAction(unittest.TestCase):
    def test_empty_partial_full_and_nonflipping_groups(self):
        # First three triples differ in label, the fourth only in its response.
        y = np.array([[1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], bool)
        maps = np.zeros((3, 4, 2), np.uint8)
        maps[1, 1:, 0] = 2
        maps[2, 2, 1] = 2
        s, rows = sw.opportunities(y, maps)
        self.assertEqual(s['group_bins'], [1, 1, 1])
        self.assertEqual((s['variable'], s['intersection'], s['unlike_pairs']), (3, 2, 6))
        self.assertEqual(s['different_pairs'], 3)
        self.assertEqual(s['both_single_address'], 0)
        self.assertEqual(s['oracle_errors'], 2)
        self.assertAlmostEqual(s['oracle_brier'], (2/3 + .5)/9)
        self.assertEqual(sum(r['distinct'] for r in rows), 3)
        maps[2, 2, 0] = 2
        self.assertEqual(sw.opportunities(y, maps)[0]['both_single_address'], 1)

    def test_full_map_matches_empirical_equivalence_classes(self):
        rng = np.random.default_rng(27)
        y = rng.integers(2, size=(9, 5)).astype(bool)
        m = rng.integers(2, size=(9, 5, 2))
        s, _ = sw.opportunities(y, m)
        loss = errors = n = 0
        for g, d in np.ndindex(3, 5):
            group = slice(g*3, g*3+3)
            z, r = y[group, d], m[group, d]
            if z.min() == z.max():
                continue
            for key in np.unique(r, axis=0):
                values = z[(r == key).all(-1)]
                loss += ((values-values.mean())**2).sum()
                errors += min(values.sum(), (~values).sum())
                n += values.size
        self.assertEqual(s['oracle_errors'], errors)
        self.assertAlmostEqual(s['oracle_brier'], loss/n)

    def test_no_flips_and_sparse_positive(self):
        y = np.ones((3, 2), bool)
        maps = np.zeros((3, 2, 1), int)
        maps[2, 0, 0] = 1
        summary, rows = sw.opportunities(y, maps)
        self.assertEqual(rows, [])
        self.assertIsNone(summary['oracle_brier'])
        self.assertEqual(summary['variable'], 1)
        with self.assertRaises(ValueError):
            sw.opportunities(y[:2], maps[:2])

    def test_purchased_reply_and_update_must_match(self):
        shape = (3, 1)
        p = np.full(shape, 0.5)
        like = np.tile(np.array([[.1, .2, .3, .4], [.2, .2, .3, .3]]), (3, 1, 2, 1, 1))
        code = np.zeros((3, 1, 2), int)
        rows = [dict(h=h, d=0, patch=1, response=0, prior=.5, posterior=2/3) for h in range(3)]
        sw.paid_arrays(rows, p, like, code)
        rows[1]['posterior'] = .5
        with self.assertRaisesRegex(ValueError, 'replay mismatch'):
            sw.paid_arrays(rows, p, like, code)
        rows[1]['response'] = 1
        with self.assertRaisesRegex(ValueError, 'unverified'):
            sw.paid_arrays(rows, p, like, code)
        rows[1]['patch'] = -1
        with self.assertRaisesRegex(ValueError, 'unverified'):
            sw.paid_arrays(rows, p, like, code)
