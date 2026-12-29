import unittest

import numpy as np
from scipy.sparse import csr_matrix

from experiments.E4_67C10_evidence.priors import N, WIDTHS, propose, query
from experiments.E4_67C10_evidence.sparse import CELLS, COST, SLOTS, empirical_choice


class TestTrainingPriors(unittest.TestCase):
    def test_matches_sparse_and_selects_full_block(self):
        bank = np.array([[[.1, 0., .5], [.2, 0., .7]],
                         [[.2, 0., .7], [.1, 0., .5]]])
        x = np.zeros((4, N), bool)
        x[[0, 3], 100] = True
        x[[1, 2], 71] = True
        hits = {k: csr_matrix(x) for k in COST}
        full = x.copy()
        full[:, 27] = True
        for a in bank[0]:
            result = query(bank, dict(hits, count=csr_matrix(full)), a)
            self.assertEqual(result['prior_block'].tolist(), [27])
            expected = empirical_choice(bank, hits, a)
            for k in COST:
                np.testing.assert_array_equal(expected[k], result['prior_'+k])

    def test_coverage_across_slots_with_redundancy(self):
        bank = np.tile([0., 0., .6], (3, 1, 1))
        x = np.zeros((3, N), bool)
        x[:2, 0] = True
        x[:2, CELLS:CELLS+12] = True
        x[2, CELLS+12] = True
        hits = {k: csr_matrix(x) for k in ('count', *COST)}
        result = query(bank, hits, bank[0, 0])
        for k, cost in COST.items():
            prior, greedy = result['prior_'+k], result['greedy_'+k]
            self.assertEqual(x[:, prior].any(1).sum(), 2)
            self.assertEqual(x[:, greedy].any(1).sum(), 3)
            self.assertEqual(greedy[0], 0)
            self.assertEqual(greedy[12//cost], CELLS+12)
            self.assertEqual(greedy[12//cost+1], CELLS)
            self.assertEqual(len(np.unique(greedy)), 144//cost)

    def test_no_positive_gain(self):
        bank = np.tile([.1, 0., .8], (1, 1, 1))
        hits = {k: csr_matrix((1, N), dtype=bool) for k in ('count', *COST)}
        result = query(bank, hits, bank[0, 0])
        for k, cost in COST.items():
            expected = np.arange(SLOTS)[:, None]*CELLS + np.arange(12//cost)
            for kind in ('greedy', 'prior'):
                np.testing.assert_array_equal(result[kind+'_'+k], expected.ravel())
        with self.assertRaisesRegex(ValueError, 'non-STOP'):
            query(bank, hits, np.zeros(3))

    def test_canonical_contract(self):
        bank = np.tile([0., 0., .75], (1, 1, 1))
        x = np.zeros((1, N), bool)
        x[0, 7] = True
        hits = {k: csr_matrix(x) for k in ('count', *COST)}
        keep = np.delete(np.arange(34), 11)
        result = propose(bank, hits, keep, np.tile(bank[0, 0], (33, 1)))
        self.assertEqual(set(result), set(WIDTHS))
        for k, width in WIDTHS.items():
            self.assertEqual(result[k].shape, (34, width))
            self.assertEqual(result[k].dtype, np.int32)
            self.assertFalse(result[k][11].any())
            self.assertTrue((result[k][keep, 0] == 7).all())
