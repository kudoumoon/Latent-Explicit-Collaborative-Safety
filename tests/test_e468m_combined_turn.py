import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import combined_turn as ct


class CombinedTurn(unittest.TestCase):
    def test_audit(self):
        r = np.array([[3, 4, 5, 2, 9], [3, 4, 2, 0, 5], [2, 4, 1, 0, 1]])
        self.assertTrue(np.array_equal(ct.sorted_rows(r), r[::-1]))

    def test_roster(self):
        self.assertEqual(sum(len(ct.stages(a))+1 for a in ct.al.ARMS)*len(ct.MODES), 42)
        self.assertEqual(ct.PINS['model'], ct.ir.lr.lev.fs.PINS['model'])
        self.assertTrue(callable(ct.al.c.ir.tr.base.setup))

    def test_dispute_cannot_hide_unchallenged_source(self):
        routes = dict(hy=1, geometry=2, shifted=3)
        arrays, records, stats = {}, {}, {}
        for stage in ct.stages('hy'):
            k = 'hy_learned_'+stage
            for tag in ('', '_risk', '_pick'):
                arrays[k+tag] = np.zeros((2, 2))
            records[k], stats[k] = [], []

        def revise(score, prior, ties, audit):
            audit.update(unknown_mid=0, unknown_no_hit=0)
            return (np.array([[1], [0]], bool), np.array([[0], [score == 1]], bool),
                    np.array([[1, 3, 2, -1]]))

        with patch.object(ct.tr, 'revise', revise), patch.object(
                ct.ir, 'predict', lambda bits, info: (bits[:, 0],)*3):
            ct.review((), ('hy', 'learned'), routes, None, None, arrays, 1, 77, records, stats, {})
        self.assertTrue(all(arrays[k][1, 0] == 1 for k in records))
        for mode in ('post', 'low', 'geo', 'wrong'):
            self.assertEqual(arrays['hy_learned_'+mode][1, 1], int(mode == 'post'))
        self.assertEqual(records['hy_learned_post'][0].tolist(), [[77, 1, 3, 2, -1]])
