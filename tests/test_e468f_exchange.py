import unittest
import numpy as np
from experiments.E4_68F_relations.exchange import match


class Exchange(unittest.TestCase):
    def test_bounds_and_no_reuse(self):
        left, right = match(np.arange(3), np.arange(3, 7), np.array([1, 1, 2, 1, 6, 2, 2]),
                            np.array([0., .1, 1., .05, 0., .7, 1.]),
                            np.array([1, 1, 0, 1, 1, 0, 1]))
        self.assertEqual(len(left), 2)
        self.assertEqual(set(right), {3, 5})
