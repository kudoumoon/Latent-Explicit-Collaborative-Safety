import unittest
import numpy as np
from experiments.E4_68C_future import prepare


class GapTest(unittest.TestCase):
    def test_near_boundary(self):
        g = np.array([-prepare.intent.d.EPS, -.1, .3])
        n = np.array([0, 1, 0])
        prepare.verify(g, n, n)
        with self.assertRaises(ValueError):
            prepare.verify(g, n, n+1)
        with self.assertRaises(ValueError):
            prepare.verify(-g, n, n)
