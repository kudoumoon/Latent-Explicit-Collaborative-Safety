import unittest
import numpy as np

from experiments.E4_68M_relations import inside_score as sc


class Exchange(unittest.TestCase):
    def test_unknown_is_bounded(self):
        y = np.array([[[True], [False]], [[False], [True]], [[False], [False]]])
        lo, hi = y.copy(), y.copy()
        hi[0, 1] = True
        lo[1] = hi[1] = ~y[1]
        r = sc.score(y, lo, hi, y, np.zeros_like(y), np.arange(3), True)
        self.assertEqual(r['flip']['correct'], 2)
        self.assertEqual(r['flip']['broke'], 1)
        self.assertEqual(r['flip']['upper'], 1)
        self.assertEqual(r['flip']['post'], 0)
        self.assertEqual(r['flip']['double_inversion'], 1)
        self.assertEqual(r['free']['unknown'], 1)

    def test_drop_no_pair(self):
        y = np.ones((3, 2, 2), bool)
        r = sc.score(~y, y, y, y, ~y, np.arange(3), np.array([True, False]))
        self.assertEqual(r['stable_danger']['repaired'], 3)
        self.assertEqual(r['danger']['ends'], 6)
        self.assertEqual(r['flip']['n'], 0)
