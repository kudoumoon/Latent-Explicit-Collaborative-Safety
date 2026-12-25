import unittest

import numpy as np

from experiments.E4_67C7E_query.score import ALL, choices, hits


class FixedBudget(unittest.TestCase):
    def test_no_fake_cg_positive(self):
        x = np.ones((2, len(ALL)))
        k = ALL.index('cg')
        x[:, k] = 0
        first = choices(x)
        self.assertEqual(first[k], -1)
        self.assertEqual(first[0], 0)
        self.assertEqual(hits(np.array([3, 0]), first).sum(), 0)

    def test_second_is_different_and_first_is_unchanged(self):
        x = np.ones((3, len(ALL)))
        x[2] = 2
        ids = choices(x, 2)
        self.assertTrue((ids == 0).all())
        self.assertTrue((choices(x) == 2).all())

    def test_no_second_available(self):
        x = np.ones((1, len(ALL)))
        self.assertEqual(hits(np.array([0]), choices(x, 0)).sum(), 0)
