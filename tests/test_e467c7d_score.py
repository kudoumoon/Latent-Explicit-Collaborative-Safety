import unittest
import numpy as np

from experiments.E4_67C7D_support.score import (
    aggregate, auc, balanced, close, contrast_metrics, DIRECTION, rank)
from experiments.E4_67C7D_support.predict import ARMS


class TestEstimates(unittest.TestCase):
    def test_pair_auc(self):
        x, y = np.array([1., 2., 5.]), np.array([0., 2., 3., 3.])
        close(auc(x, y), rank(x[:, None]-y).mean())
        close(auc(x, y)+auc(y, x), 1.)
        self.assertRaises(ValueError, auc, x, np.array([]))

    def test_balance(self):
        d = np.array([[1., 1., 1.], [0., 0., 0.]])
        x = np.array([True, True, False])
        close(balanced(d, x, ~x), [.5, .5])

    def test_hierarchy(self):
        rows = [('g', 'x', 1, [1, 0]), ('g', 'x', 2, [1, 0]), ('g', 'y', 1, [0, 1]),
                ('h', 'z', 1, [0, 0])]
        totals = aggregate(rows, ['main', 'base'], True)
        close(totals['main']['macro'], 1/3)
        close(totals['main']['history_first']['macro'], .25)
        close(totals['base']['history_diff']['macro'], 0.)

    def test_coverage_shortcut(self):
        b = np.zeros((34, 2, 8), dtype=np.int16)
        b[6, :, 0], b[20, :, 0] = [2, 1], [1, 2]
        y = np.zeros((34, 2), dtype=bool)
        y[6, 0] = y[20, 1] = True
        p = {m+'_z': np.ones((2, 8)) for m in (*ARMS, 'c4')}
        p.update(bins=b, cg=b.sum(-1))
        rows = {}
        contrast_metrics(p, 'g', 'i', y, ['BLOCK']*34, [],
                         lambda k, a, v, names: rows.update({k: np.asarray(v)}))
        close(rows['auc_net'][:6], .5)
        close(rows['auc_raw'], 1.)
        self.assertNotIn('varying_net', rows)
