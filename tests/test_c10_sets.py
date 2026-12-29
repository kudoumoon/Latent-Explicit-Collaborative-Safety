import unittest
import numpy as np

from experiments.E4_67C10_evidence.separability import compare, within


class AddressSets(unittest.TestCase):
    def test_disjoint_and_packed_agree(self):
        x = np.eye(5, dtype=bool)
        y = np.roll(x, 1, 1)
        x[0] = y[0] = False
        y[1] = False
        y[2] = x[2]
        t = compare(x, y)
        self.assertEqual(t, dict(pairs=5, both_empty=1, one_empty=1, both_separate=2, intersect=1))
        self.assertEqual(t, compare(np.packbits(x, axis=1), np.packbits(y, axis=1)))

    def test_all_same(self):
        a = np.zeros((34, 3))
        a[1:, 2] = np.repeat(np.arange(1, 5), [9, 9, 9, 6])
        hit = a[:, 2:] != 0
        self.assertEqual(within(hit, a)['intersect'], 123)
        self.assertEqual(within(np.zeros_like(hit), a)['both_empty'], 123)
