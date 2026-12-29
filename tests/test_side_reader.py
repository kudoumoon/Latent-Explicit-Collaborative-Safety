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
        # The gate has opposite signs. Keep the key in the resolvable range.
        with torch.random.fork_rng(devices=[]):
            early = SideReader(5, True)
        with torch.no_grad():
            early.kv.weight[0].fill_(-.01)
            early.kv.bias[0].zero_()
        _, w = early(x)
        self.assertTrue((w[:, 0, 0, -1] < w[:, 1, 0, -1]).all())
        self.assertTrue((w[:, 0, 1, -1] > w[:, 1, 1, -1]).all())
        early.early = False
        _, w = early(x)
        self.assertTrue(torch.equal(w[:, 0], w[:, 1]))

    def test_fp32_gate_can_saturate(self):
        """Extreme negative keys may round both null probabilities to one."""
        from wms.side_reader import SideReader, torch
        with torch.random.fork_rng(devices=[]):
            early = SideReader(5, True).float()
        x = torch.full((1, 2, 4, 5), 20., dtype=torch.float32)
        with torch.no_grad():
            early.kv.weight[0].fill_(-.25)
            early.kv.bias[0].zero_()
            _, w = early(x)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue((w[..., -1] == 1).all())
        self.assertTrue((w[:, 0, 0, :-1] > w[:, 1, 0, :-1]).all())
