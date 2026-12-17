import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch required for trained reader')
class SideTest(unittest.TestCase):
    def test_gate_and_fold(self):
        from wms.side_reader import SideReader, scale, torch
        x = torch.zeros(3, 2, 4, 5)
        x[1] = 2
        x[2] = 20
        z, mu, rms = scale(x, [0, 1])
        self.assertTrue((mu == 1).all() and rms == 1 and (z[2] == 19).all())
        early = SideReader(5, True)
        _, w = early(x)
        self.assertTrue((w[:, 0, 0, -1] < w[:, 1, 0, -1]).all())
        early.early = False
        _, w = early(x)
        self.assertTrue(torch.equal(w[:, 0], w[:, 1]))
