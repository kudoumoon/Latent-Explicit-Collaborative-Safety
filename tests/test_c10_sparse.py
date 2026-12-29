import unittest

import numpy as np
from scipy.sparse import csr_matrix

from experiments.E4_67C10_evidence.sparse import (
    CELLS, COST, SLOTS, audit, empirical_choice, geo_choice, replay)


class SparseControl(unittest.TestCase):
    def test_angular_and_unique(self):
        rays = np.zeros((SLOTS, CELLS, 3))
        rays[:, :, 0] = 1.
        rays[:, 3, :] = [0., 0., 1.]
        rays[:, 6, :] = [0., 0., -1.]
        for p in COST.values():
            a = geo_choice(np.zeros((SLOTS, 3)), rays, np.array([0., 0., .7]), 12//p)
            self.assertEqual(a[0], 3)
            self.assertFalse(np.any(a % CELLS == 6))
            audit(np.tile(a, (33, 1)), p)

    def test_nearest_metric_and_order(self):
        bank = np.array([[[.1, 0., .5], [.2, 0., .7]],
                         [[.2, 0., .7], [.1, 0., .5]]])
        x = np.zeros((4, SLOTS*CELLS), bool)
        x[[0, 3], 70] = True
        x[[1, 2], 40] = True
        def choose(a, y):
            return empirical_choice(a, {k: csr_matrix(y) for k in COST}, np.array([.1, 0., .5]))
        out = choose(bank, x)
        perm = choose(bank[:, ::-1], x[[1, 0, 3, 2]])
        for k in COST:
            self.assertEqual(out[k][0], 70)
            np.testing.assert_array_equal(out[k], perm[k])

    def test_cost_one_history(self):
        shape = (34, SLOTS*CELLS)
        y = {k: np.zeros(shape, np.uint8) for k in ('count', 'one', 'four')}
        p = dict(keep=np.arange(33)[None])
        y['count'][1, 0] = 1
        y['one'][1, 0] = 1
        y['count'][2, 100] = 1
        y['four'][2, 100] = 1
        for k, n in COST.items():
            a = (np.arange(SLOTS)[:, None]*CELLS + np.arange(12//n)).ravel()
            for kind in ('geo', 'prior'):
                p[kind+'_'+k] = np.tile(a, (1, 33, 1))
        t, m = replay(y, p, 0)
        self.assertEqual(t['full'], 2)
        self.assertEqual(t['geo_one_hits'], 1)
        self.assertEqual(t['prior_four_missed_available'], 1)
        self.assertEqual(t['geo_four_unique_pixels'], 144)
        self.assertEqual(t['prior_one_gross_pixels'], 4752)
        self.assertFalse(m['geo_four'].any())
        p['geo_one'][0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'budget'):
            replay(y, p, 0)

    def test_no_stop_hit(self):
        y = dict(count=np.zeros((34, 1), dtype=np.uint8))
        y['count'][-1] = 1
        with self.assertRaisesRegex(ValueError, 'STOP'):
            replay(y, dict(keep=np.arange(33)[None]), 0)
