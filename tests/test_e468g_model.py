import unittest
import torch

from experiments.E4_68G_relations.model import Event, MODES, contrast, loss


class TestEvent(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        b, a, n = 3, 4, 8
        self.h = torch.randn(b, 5, n, 9)
        self.data = [torch.randn(b, 5, n, 16), torch.randn(b, a, 4),
                     -torch.rand(b, a, 5*n), torch.rand(b, a, 5*n), torch.randn(b, a),
                     torch.randint(0, n, (b, 5, n, 4), dtype=torch.int32),
                     torch.rand(b, 5, n, 4)*.2]
        self.y = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.], [0., 1., 1., 0.]])
        self.unknown = torch.full((b, a, n), -1, dtype=torch.int8)

    def test_finite_and_backprop(self):
        for mode in MODES:
            net = Event(mode, channels=9, width=4)
            pred = net(self.h, self.data)
            self.assertEqual(pred[0].shape, self.y.shape)
            t = self.unknown.clone()
            t[0, 0, 1], t[1, 0, 1] = 1, 0
            reply = torch.zeros_like(pred[3], dtype=torch.bool)
            pos = torch.zeros_like(pred[1], dtype=torch.bool)
            pos[0, 0, 0, 1] = True
            value, parts = loss(pred, (self.y, pos, t, reply), mode)
            self.assertTrue(torch.isfinite(parts).all())
            value.backward()
            if mode != 'depth':
                self.assertGreater(net.projection.weight.grad.abs().sum(), 0.)
            self.assertEqual(parts.numel(), 7)

    def test_masked_disagreement(self):
        v = torch.rand_like(self.unknown, dtype=torch.float32)
        self.assertEqual(contrast(v, self.unknown, self.y), 0)
        t = self.unknown.clone()
        t[0, 0, 0] = 1
        t[1, 0, 0] = 0
        self.assertAlmostEqual(float(contrast(v, t, self.y)),
                               float(torch.nn.functional.softplus(v[1, 0, 0]-v[0, 0, 0])), 6)

    def test_no_depth_leak_and_g_offset(self):
        net = Event('depth', channels=9, width=4)
        prior = net(None, self.data)
        other = self.data[:5] + [None, None]
        self.assertTrue(torch.equal(net(self.h, other)[0], prior[0]))
        other[4] = other[4]+1
        self.assertTrue(torch.allclose(net(None, other)[0], prior[0]+1, atol=1.e-6))

    def test_permutation_and_background(self):
        net = Event('early', channels=9, width=4)
        x = net(self.h, self.data)
        y = net(self.h.flip(2), self.data)
        self.assertTrue(torch.allclose(x[0]-x[4], y[0]-y[4], atol=1.e-6))
        self.assertFalse(torch.allclose(x[0], y[0]))
        order = [1, 3, 0, 2]
        shuffled = [v[:, order] if 1 <= j <= 4 else v for j, v in enumerate(self.data)]
        for left, right in zip(x, net(self.h, shuffled)):
            self.assertTrue(torch.allclose(left[:, order], right, atol=1.e-6))

    def test_constant_gate_and_bound_risk(self):
        net = Event('constant', channels=9, width=4)
        b = torch.rand(3, 10, 3, 8)
        c = torch.rand(3, 4, 10, 8)
        a = self.data[1]
        self.assertTrue(torch.equal(net.combine(b, a, c), net.combine(b, -a, c)))
        net.mode = 'early'
        self.assertFalse(torch.equal(net.combine(b, a, c), net.combine(b, -a, c)))
        x = net(self.h, self.data)
        # A genuine gradient to the spatial address field is required of the main arm.
        x[0].sum().backward()
        self.assertGreater(net.fields.weight.grad[0].abs().sum(), 0)
