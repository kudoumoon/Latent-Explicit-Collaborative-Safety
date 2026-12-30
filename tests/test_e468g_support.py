import unittest
import numpy as np
from experiments.E4_68G_relations.support import floor


class SupportTests(unittest.TestCase):
    def test_block_weighted_l1_floor(self):
        x = np.array([3, 3, 10])
        left = np.array([[[0., .01, .05]]])
        self.assertAlmostEqual(floor(x, left, left+.004), 1.5)
        self.assertEqual(floor(x, left, left+.01), 0.)
        self.assertIsNone(floor(x[:0], left[..., :0], left[..., :0]))
