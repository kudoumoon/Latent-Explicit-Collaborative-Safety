import unittest
import numpy as np

from experiments.E4_67C15_sources import budget


class BudgetTest(unittest.TestCase):
    def test_true_alternation(self):
        p = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        q = np.array([[0, 4, 2, 3], [1, 2, 3, 4]])
        np.testing.assert_array_equal(budget.alternate(p, q), [[0, 4, 1, 2], [1, 2, 3, 4]])
        np.testing.assert_array_equal(budget.order(np.ones((1, 5))), [[0, 1, 2, 3]])

    def test_suppressed_positive(self):
        hit = np.array([[True, False, True]])
        alarm = np.array([[False, True, True]])
        z = budget.counts(hit, alarm, dict(m=np.ones_like(hit)), np.zeros_like(hit, int),
                          np.array([0]))['m']
        self.assertEqual([z[k] for k in ('lookups', 'gated_lookups', 'hits', 'gated_hits',
                                         'suppressed')], [12, 8, 2, 1, 1])
