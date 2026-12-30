import unittest

import torch

from experiments.E4_68J_evidence.residual import condition, design


class Residual(unittest.TestCase):
    def test_residual_nulls(self):
        s = torch.randn(2, 3, 8)
        v = torch.randn(2, 3, 8, 5)
        m = torch.rand(2, 3, 4, 8)
        for x, y in ((v, m*0.), (v, m*0.+1.), (v*0.+1., m)):
            self.assertLess(condition(s, x, y)[0].abs().max(), 1.e-12)

    def test_pair_balance(self):
        s = torch.zeros(3, 1, 2)
        v = torch.tensor([1., -1.]).view(1, 1, 2, 1).expand(3, 1, -1, -1)
        m = torch.tensor([1., 0.]).view(1, 1, 1, 2).expand(3, 1, -1, -1)
        x = design(s, v, m, s, v)
        torch.testing.assert_close(x['local'], -x['displaced'])
        torch.testing.assert_close(x['local'], x['next'])
        self.assertEqual(x['local'].mean().item(), 1.)
        self.assertEqual(x['average'].mean().item(), 0.)
