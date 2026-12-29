import unittest
import torch
from experiments.E4_68G_relations.exchange import Event, decompose, event


class Exchange(unittest.TestCase):
    def test_exact_two_factor_paths(self):
        net = Event('early', 8, 3)
        with torch.no_grad():
            net.pool.weight[0, 1] = .7
        q = torch.tensor([[.7, .2, .1]])
        v = torch.tensor([[.8, -.1, .6]])
        a, b = decompose(net, q, v, q.flip(1), -v)
        self.assertTrue(torch.allclose(a+b, event(net, q, v)-event(net, q.flip(1), -v)))
        a, b = decompose(net, q, v, q.flip(1), v)
        self.assertTrue(torch.allclose(b, torch.zeros_like(b)))
