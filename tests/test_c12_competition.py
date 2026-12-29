import unittest
import numpy as np

from experiments.E4_67C12_diagnosis.competition import COUNT, four_plans, old_support, tallies


class SelectionTest(unittest.TestCase):
    def test_outside_only_and_gauge(self):
        m = np.zeros(COUNT, bool)
        m[11] = True
        q = -np.arange(COUNT, dtype=float)
        logits = np.stack([q, q])
        logits[1, 12] = 1.
        p, n = four_plans(logits, m)
        np.testing.assert_array_equal(n[:, 0], [1, 0, 1, 0])
        logits[1] -= 100
        other, n2 = four_plans(logits, m)
        np.testing.assert_array_equal(p[[0, 3]], other[[0, 3]])
        self.assertNotEqual(n[1, 0], n2[1, 0])

    def test_signed_tally(self):
        q = np.zeros((2, COUNT))
        v = np.zeros((2, COUNT, 18), np.int8)
        v[0, 0, 17] = -1
        plans, _ = four_plans(q, v.any((0, 2)))
        x = tallies(v, plans)
        self.assertEqual(x.sum(), -4)
        self.assertEqual(x[0, 3, 17], -1)

    def test_current_not_common_old(self):
        t = np.array([[0, 0, 1, 1, 0, 0, 0, 1, 1], [1, 1, 1, 0, 1, 1, 1, 1, 0]])
        d = old_support(t)
        self.assertEqual(d['remaining'], {'10': 1})
        self.assertEqual(d['common_exact'], 1)
