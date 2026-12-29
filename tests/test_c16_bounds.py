import unittest
import numpy as np
from experiments.E4_67C16_value import bounds


class BoundsTest(unittest.TestCase):
    def test_fixed(self):
        t = np.ones((2, 9), bool)
        t[1, :] = False
        t[1, [3, 5]] = True
        self.assertEqual(bounds.fixed(t)[0].tolist(), list(range(9)))
        self.assertEqual(bounds.fixed(t)[1].tolist(), [3, 3, 5]*3)

    def test_pair_oracle(self):
        x = np.zeros((14, 2, 9), int)
        x[:4, 1, 3] = 2
        x[4:7, 0, 2] = 3
        x[7:, 0, 2] = 1
        x[7:, 1, 2] = 2
        out = bounds.compare(x)
        self.assertEqual(out['one']['prior_by_layout'], [9, 14])
        self.assertEqual(out['one']['gain_by_layout'], [8, 0])
        self.assertEqual(out['both']['prior_by_layout'], [17, 21])
        self.assertEqual(out['both']['gain_by_layout'], [0, 0])

    def test_one_address_per_side(self):
        x = np.eye(7, 9, dtype=int)[:, None]
        out = bounds.compare(np.repeat(x, 2, axis=1))
        self.assertEqual(out['one']['prior'], 1)
        self.assertEqual(out['both']['prior'], 2)
        self.assertEqual(out['both']['adaptive'], 14)
