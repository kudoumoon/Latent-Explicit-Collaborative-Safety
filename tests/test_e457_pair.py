import unittest

import torch

from experiments.E4_57_pair.extract import rotate


class Pair(unittest.TestCase):
    def test_spatial_shift(self):
        v = torch.arange(2*6240*2).view(2, 6240, 2)
        y = rotate(v, 4)
        self.assertTrue(torch.equal(rotate(y, -4), v))
        self.assertTrue(torch.equal(y[:, ::52], v[:, 48::52]))
        self.assertTrue(torch.equal(rotate(v, 0), v))
