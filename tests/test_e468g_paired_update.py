import json
import unittest

import numpy as np

from experiments.E4_68G_relations.paired_update import CELLS, evaluate


class PairedUpdate(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]], bool)
        self.address = np.array([[5, 6], [5, 7], [5, 8], [0, 0], [0, 0], [0, 0]])
        self.code = np.array([[0, 2], [0, 2], [1, 3], [0, 0], [0, 0], [0, 0]])
        self.like = np.full((*self.y.shape, 2, 4), .25)
        self.like[0, 0, 1] = [.5, .125, .25, .125]
        self.like[1:3, 0, 1] = [.125, .25, .25, .375]
        self.prior = np.full(self.y.shape, .5)
        self.posterior = np.array([[.9, .2], [.4, .5], [.1, .1], [.1, .9], [.1, .9], [.1, .9]])

    def run_case(self):
        return evaluate(self.y, self.address, self.code, self.like, self.prior, self.posterior)

    def test_four_cells_keep_tables_and_do_not_swap_different_addresses(self):
        public, rows = self.run_case()
        json.dumps([public, rows], allow_nan=False)
        self.assertEqual(len(public['parents']), 2)
        self.assertEqual([public['all']['cells'][c]['n'] for c in CELLS], [1]*4)
        same, diff = [next(r for r in rows if r['cell'] == c) for c in CELLS[:2]]
        self.assertAlmostEqual(same['real'], np.log(4))
        self.assertEqual(same['net'], 0.)
        self.assertAlmostEqual(diff['real'], np.log(2))
        self.assertAlmostEqual(diff['swapped'], 0.)
        self.assertAlmostEqual(diff['net'], np.log(2)/2)
        for row in rows:
            self.assertTrue(self.y[row['block_h'], row['d']])
            self.assertFalse(self.y[row['legal_h'], row['d']])
            if row['block_patch'] != row['legal_patch']:
                self.assertIsNone(row['swapped'])
                self.assertIsNone(row['net'])
        self.assertEqual(public['all']['net']['n'], 2)
        self.assertEqual(public['all']['real']['n'], 4)

    def test_discordant_triples_only_and_no_duplicate_brier(self):
        report, _ = self.run_case()
        all_pairs = report['all']
        self.assertEqual((all_pairs['pairs'], all_pairs['triples']), (4, 2))
        self.assertEqual(all_pairs['prior']['tie'], 4)
        self.assertEqual(all_pairs['posterior']['win'], 3)
        self.assertEqual(all_pairs['posterior']['loss'], 1)
        self.assertEqual(all_pairs['prior']['brier_n'], 6)
        expected = ((self.posterior[:3]-self.y[:3])**2).mean()
        self.assertAlmostEqual(all_pairs['brier_change'], expected-.25)
        self.assertEqual(report['parents'][0], all_pairs)
        empty = report['parents'][1]
        self.assertEqual(empty['pairs'], 0)
        self.assertIsNone(empty['posterior']['brier'])
        self.assertIsNone(empty['net']['mean'])

    def test_no_reversals_and_invalid_inputs(self):
        self.y[:] = True
        report, rows = self.run_case()
        self.assertFalse(rows)
        self.assertIsNone(report['all']['brier_change'])
        self.code[0, 0] = -1
        with self.assertRaises(ValueError):
            self.run_case()
        self.code[0, 0] = 0
        self.like[0, 0, 0] = [0., .5, .25, .25]
        with self.assertRaises(ValueError):
            self.run_case()
        with self.assertRaises(ValueError):
            evaluate(*(v[:-1] for v in (self.y, self.address, self.code, self.like,
                                         self.prior, self.posterior)))
