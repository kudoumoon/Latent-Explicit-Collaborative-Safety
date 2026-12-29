import unittest
import torch
from experiments.E4_68G_relations.transport import paired


class TestLinks(unittest.TestCase):
    def test_no_hidden_in_rejection(self):
        x = torch.arange(5*2*48.).reshape(1, 5, 2, 48).requires_grad_()
        i = torch.full((1, 5, 2, 4), -1, dtype=torch.int32)
        w = torch.zeros_like(i, dtype=torch.float32)
        m, delta, mass = paired(x, i, w)
        self.assertTrue(torch.equal(m, x))
        self.assertEqual(delta.abs().sum() + mass.sum(), 0)
        m.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
