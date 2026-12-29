import unittest

import numpy as np
from experiments.E4_67C4_safety.intervene import choose


class PairTests(unittest.TestCase):
    def test_same_slot_exclusion(self):
        count = np.zeros((2, 2, 391))
        count[0, 0, :3] = (5, 10, 4)
        count[0, 1, 1] = 1
        diff = np.ones(391, bool)
        cover = np.ones((2, 391))
        mag = np.zeros(391)
        mag[[0, 1, 2, 3, 390]] = (1., 1., 1., 1.1, 1.)
        self.assertEqual(choose(count, diff, cover, mag), [0, 3])
        mag[3] = 0.
        self.assertEqual(choose(count, diff, cover, mag), [0])
        diff[:] = False
        self.assertEqual(choose(count, diff, cover, mag), [])
