import unittest

import numpy as np

from experiments.E4_67C23_relation import balance as b


class Counts(unittest.TestCase):
    def test_count_distance(self):
        for x in range(17):
            for y in range(17-x):
                u, v = np.arange(16) < x, np.arange(16) >= 16-y
                self.assertEqual(np.count_nonzero(u != v), x+y)
                self.assertEqual(np.count_nonzero(b.counts(u) != b.counts(v)), abs(x-y))

    def test_same_opportunity_different_winner(self):
        flags = np.zeros((2, 144, 16), bool)
        flags[0, 0, :6] = True
        flags[0, 3, 6:12] = True
        flags[0, 5, 12] = True
        proof = np.arange(144) == 0
        v = np.ones((2, 144, 4))
        self.assertEqual(b.a.choose(proof, [0], flags, v, v)[-1], 5)
        self.assertEqual(b.a.choose(proof, [0], b.counts(flags), v, v)[-1], 3)
