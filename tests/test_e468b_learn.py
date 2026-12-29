import unittest

import torch

from experiments.E4_68B_value import learn as b


class EventTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6801)
        self.x = torch.randn(4, 9, 4, 2, 2, 7, dtype=torch.double)
        self.g = torch.randn(4, 3, 9, 12, dtype=torch.double)
        self.proof = torch.zeros(4, 3, 9, dtype=torch.bool)
        self.proof[:2, 1:, 2:5] = True
        self.y = self.proof.any(-1)
        self.r = torch.rand(4, 3, 9)>.5
        self.eligible = ~self.y

    def test_prefix_probability(self):
        z = torch.randn(4, 3, 10, dtype=torch.double)*6
        torch.testing.assert_close(b.pieces(z).logcumsumexp(1).sigmoid(),
                                   1-(-z).sigmoid().cumprod(1), atol=1e-13, rtol=0)
        x = torch.tensor([[[1.], [2.], [3.]]], dtype=torch.double, requires_grad=True)
        b.hazard_loss(x, self.y[:1, :, None], True).sum().backward()
        self.assertEqual(x.grad[0, 2, 0].item(), 0)
        self.assertLess(x.grad[0, 1, 0].item(), 0)

    def test_split_equals_residual(self):
        src = b.a.net.Reader(dim=7).double()
        net = b.Reader('split', 7).double()
        net.load_state_dict(src.state_dict())
        a = src(self.x, self.g, self.r)
        v = net(self.x, self.g, self.r)
        for j in (1, 2, 3, 4):
            torch.testing.assert_close(a[j], v[j])
        torch.testing.assert_close(a[3], v[0])

    def test_request_slice(self):
        net = b.Reader('set', 7).double()
        before = net(self.x, self.g, self.r)
        end = net(self.x[:1], self.g[:1, :2], self.r[:1, :2])
        for x, y in zip(before, end):
            torch.testing.assert_close(x[:1, :2], y, rtol=0, atol=1e-12)
        r = self.r.clone()
        r[:, :, 4] = ~r[:, :, 4]
        for x,y in zip(before[:3], net(self.x, self.g, r)[:3]):
            self.assertTrue(torch.equal(x[:, :, :5], y[:, :, :5]))
            self.assertTrue(torch.equal(x[:, :, 6:], y[:, :, 6:]))

    def test_training(self):
        for arm in b.ARMS:
            m = b.Reader(arm, 7).double()
            args = (self.x, self.g, self.r, self.proof, self.y, self.eligible)
            b.optimize(m, args, 1, epochs=1)
            f = b.forecast(m, self.x, self.g)
            self.assertEqual('future' in f, arm != 'isolated')
            self.assertTrue(m.event.weight.grad.abs().sum() > 0)
            if arm == 'isolated':
                self.assertIsNone(m.source.weight.grad)

    def test_eligibility(self):
        v = torch.zeros(4, 3, 9, 3, requires_grad=True)
        b.anticipation(v, self.proof, self.eligible, True).backward()
        self.assertTrue((v.grad[:2] == 0).all())
        self.assertTrue((v.grad[2:, :2] != 0).all())
        a = torch.ones_like(self.eligible)
        self.assertEqual(b.anticipation(v, self.proof, a, True),
                         b.anticipation(v, self.proof, a, False))
