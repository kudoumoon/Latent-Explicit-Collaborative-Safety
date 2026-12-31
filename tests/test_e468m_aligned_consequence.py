import unittest

import torch

from experiments.E4_68M_relations import aligned_consequence as m


class Alignment(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(6835)
        t = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.double)
        x = t(4, 3, 5, 2)
        vis = torch.ones(x.shape[:-1], dtype=torch.bool)
        vis[..., -1] = False
        target = vis.double()/4.
        delta = t(4, 3, 5, 3)*.1
        plane = torch.diag(torch.tensor([1., 1., 0.], dtype=torch.double))[None].expand(4, -1, -1)
        action = (t(4, 3, 3)*.4) @ plane
        points = t(4, 3)*.25+.3
        lo = t(4, 3)*.035
        hi = lo+.034
        self.theta = t(2).requires_grad_(True)
        self.args = (x, delta, vis, target, points, plane, action, lo, hi, target.new_ones(4)/4.)

    def test_sweep_derivative(self):
        f = lambda w: m.loss(w, *self.args, 'joint')[0]
        self.assertTrue(torch.autograd.gradcheck(f, self.theta))

    def test_invisible_no_effect(self):
        before = m.loss(self.theta, *self.args, 'joint')[0]
        self.args[0][:, :, -1] = 1.e6
        self.args[1][:, :, -1] = -1.e5
        after = m.loss(self.theta, *self.args, 'joint')[0]
        self.assertEqual(before.item(), after.item())

    def test_objective(self):
        a, trace = m.loss(self.theta, *self.args, 'joint')
        b = m.loss(self.theta, *self.args, 'physical')[0]
        c = m.loss(self.theta, *self.args, 'correspond')[0]
        self.assertAlmostEqual(a.item(), (b+c-trace[-1]).item(), places=12)
        w, path, n = m.learn(self.theta.detach(), self.args, 'joint')
        self.assertTrue(n and path[-1, 0] < path[0, 0] and torch.isfinite(w).all())
