import unittest
import torch

from experiments.E4_68M_relations.anchored import Anchored
from experiments.E4_68M_relations.curve_model import ARMS, Curve


class AnchoredRead(unittest.TestCase):
    def test_priority_excludes_every_historical_input(self):
        torch.manual_seed(6829)
        n = 7
        ids = torch.randint(0, n, (3, 5, n, 3))
        mass = torch.rand(3, 5, n, 3)
        obs = torch.randn(3, 5, n, 16)
        obs[:, -1, :, :8] = torch.randn(1, n, 8)
        obs.requires_grad_()
        h = torch.randn(3, 5, n, 10, requires_grad=True)
        center = torch.randn(1, n, 3).expand(3, -1, -1)
        valid = torch.ones(3, n, dtype=torch.bool)
        action = torch.randn(1, 4, 3).expand(3, -1, -1)
        for arm in ARMS:
            ref = Curve(arm, channels=10)
            net = Anchored(arm, channels=10)
            net.load_state_dict(ref.state_dict())
            base, constrained = (m.encode(h, obs, ids, mass) for m in (ref, net))
            self.assertTrue(torch.equal(base[..., 1:], constrained[..., 1:]))
            out = net(h, (obs, ids, mass, center, action, valid))
            support = out['support']
            torch.testing.assert_close(support, support[:1].expand_as(support))
            self.assertFalse(torch.equal(out['gap'][0], out['gap'][1]))
            grad, hidden = torch.autograd.grad(support.sum(), (obs, h), allow_unused=True)
            self.assertTrue(hidden is None or (hidden == 0).all())
            self.assertEqual(grad[:, :-1].abs().sum().item(), 0.)
            self.assertEqual(grad[:, -1, :, 8:].abs().sum().item(), 0.)
            self.assertGreater(grad[:, -1, :, :8].abs().sum().item(), 0.)
