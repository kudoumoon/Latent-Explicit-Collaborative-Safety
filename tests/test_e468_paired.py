import unittest
import torch
from experiments.E4_68A_relation import paired, relation


class Paired(unittest.TestCase):
    def test_identity(self):
        torch.manual_seed(68)
        p = torch.randn(10, 3, dtype=torch.double)
        a, b = p.chunk(2)
        torch.testing.assert_close(paired.cost(p, True)-paired.cost(p, False), -2*(a*b).mean())
        self.assertEqual(float(paired.cost(torch.cat([a,a]), True)), 0.)

    def test_marginal_matches_original(self):
        torch.manual_seed(5)
        m = relation.Reader(dim=8).double()
        h = torch.randn(2, 9, 4, 2, 2, 8, dtype=torch.double)
        g = torch.randn(2, 3, 9, 12, dtype=torch.double)
        proof = torch.rand(2, 3, 9)>.4
        a, b = paired.errors(m, h, g, proof)
        z, s, *_ = m(h, g, ~proof)
        torch.testing.assert_close(a, z[:, :, 0].logcumsumexp(1).sigmoid()-proof.any(-1).double())
        torch.testing.assert_close(b, s[:, :, 0].logcumsumexp(1).sigmoid()-proof.double())
        (paired.cost(a, True)+paired.cost(b, True)).backward()
        self.assertGreater(m.layer[0].weight.grad.abs().sum(), 0.)
