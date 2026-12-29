import unittest
import torch
from experiments.E4_68A_relation.capture import tiles


class Tiles(unittest.TestCase):
    def test_addresses(self):
        x = torch.arange(4*30*52).reshape(4, 1560, 1)
        for s in (0, 37, 389):
            i, j = divmod(s, 26)
            want = x[1:3].reshape(2, 30, 52)[:, 2*i:2*i+2, 2*j:2*j+2]
            self.assertTrue(torch.equal(tiles(x, [s])[0, :, :, 0], want.reshape(2, 4).T))
