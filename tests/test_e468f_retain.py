import unittest
import numpy as np

from experiments.E4_68F_relations.retain import select


class Retain(unittest.TestCase):
    def test_redundant_and_contradicted(self):
        p = np.zeros((4, 34))
        p[0, 2] = p[1, 2] = .9
        p[2, 3] = .6
        p[3, 4] = .5
        x = p > .7
        ref = p == .5
        kept = select(p, x, ref)
        self.assertEqual(kept['relation'], (0, 2))
        self.assertEqual(kept['replies'], (0, 3))
        self.assertEqual(kept['joint'], (0, 3))
        for pair in kept.values():
            self.assertEqual(len(set(pair)), 2)
