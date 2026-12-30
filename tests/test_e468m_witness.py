import unittest
import torch

from experiments.E4_68M_relations.witness import (Witness, Fixed, local_loss, readout,
                                                  change, summary, calibrate)


class WitnessTest(unittest.TestCase):
    def test_missing_points_do_not_vote_against_penetration(self):
        labels = torch.tensor([1, -1, 0]).view(3, 1, 1)
        good = torch.tensor([1., -20., -1.]).view_as(labels)
        self.assertLess(float(change(good, labels)), float(change(-good, labels)))
        moved = good.clone()
        moved[1] = 20.
        self.assertEqual(float(change(good, labels)), float(change(moved, labels)))
        z = {'point': good.requires_grad_(), 'site': torch.zeros(3, 1, 5),
             'avail': torch.zeros(3, 1, 1)}
        loss, _ = local_loss(z, torch.zeros(3, 1, 5, 1, dtype=torch.bool), labels, 'witness')
        loss.backward()
        self.assertEqual(float(good.grad[1]), 0.)
        self.assertGreater(float(good.grad[2]), 0.)

    def test_monotonicity_and_geometry(self):
        torch.manual_seed(68)
        p, q = torch.randn(4, 3, 16), torch.randn(4, 3, 16)
        x = summary(q, p)
        code = torch.arange(4).view(-1, 1).expand(-1, 3)
        law = calibrate(x, code, 8)
        self.assertTrue((law['weight'] >= 0.).all())
        m = torch.randn(4, 3)
        left = readout(x, m, law)
        right = readout(summary(q, p+2), m, law)
        self.assertTrue((right['risk'] >= left['risk']-1.e-6).all())
        torch.testing.assert_close(right['state'][..., 1::2].sum(-1), m.sigmoid())
        self.assertFalse(torch.equal(x, summary(q, p, unbound=True)))
        with self.assertRaises(ValueError):
            calibrate(x, torch.zeros_like(code))

    def test_local_forward(self):
        b, a, n = 3, 4, 6
        x = (torch.randn(b, 5, n, 16), torch.randn(b, a, 4), torch.randn(b, a, 5*n),
             torch.rand(b, a, 5*n), torch.randn(b,a), torch.randn(b,a), torch.rand(b,a,4,n),
             torch.full((b,5,n,4), -1, dtype=torch.int32), torch.zeros(b,5,n,4))
        h = torch.randn(b,5,n,12)
        for arm in ('geometry', 'misplaced', 'witness', 'noswap'):
            net = Witness(arm, channels=12)
            out = net(h, x)
            labels = torch.randint(-1, 2, (b,a,n))
            cost, _ = local_loss(out, torch.zeros(b,a,5,n,dtype=torch.bool), labels, arm)
            cost.backward()
            self.assertEqual(out['site'].shape, (b,a,5*n))
            self.assertIs(net.project[0].weight.grad is None, arm == 'geometry')
        self.assertEqual(Fixed()(x).shape, (b,a))
