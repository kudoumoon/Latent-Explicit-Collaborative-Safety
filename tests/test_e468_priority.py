import unittest
import numpy as np
from experiments.E4_68A_relation.priority import profile


class Priority(unittest.TestCase):
    def test_tie(self):
        info = profile(np.array([1., 1., 0., 2.]), np.array([True, False, True, True]), 2)
        self.assertEqual(info['hit_ranks'], [1, 2, 4])
        self.assertEqual(info['fixed'], 2)
        self.assertEqual(info['tie']['low'], 1)
        self.assertEqual(info['tie']['high'], 2)
