import unittest
import torch
from torch.nn import functional as F

from experiments.E4_67C25_response.network import Response, objective, posterior, comparisons
from experiments.E4_67C25_response.fit import propose


class Scenarios(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.manual_seed(31)
        h = torch.randn(4, 18, 2, 16, dtype=torch.double)
        self.x = dict(h=h, index=torch.arange(9).expand(4, 6, 9),
                      segment=torch.rand(4, 6, 9, 4, dtype=h.dtype),
                      moves=torch.randn(1, 6, 2, dtype=h.dtype).expand(4, 6, 2),
                      geo=torch.rand(4, 6, 9, 5, dtype=h.dtype),
                      mask=torch.ones(4, 6, 9, dtype=torch.bool))

    def test_compression(self):
        model = Response(2, 16, 5, 'early', 4).double()
        a = torch.randn(4, 6, 9, 4, dtype=torch.double)
        h = self.x['h']
        for arm in ('early', 'late'):
            model.mode = arm
            x = model.project(h, self.x['index'], a)
            u = h[:, None, :9, 0]
            p = model.projection[0]
            g = 1+a @ model.basis[0]
            ref = p(u*g.repeat_interleave(4, -1)) if arm == 'early' else F.linear(u, p.weight)*g+p.bias
            torch.testing.assert_close(x[..., :4], ref)
        y = model(**self.x, off=True)
        model.mode = 'early'
        for a, b in zip(y, model(**self.x, off=True)):
            torch.testing.assert_close(a, b)

    def test_arms(self):
        for m in ('early', 'late', 'geo'):
            model = Response(2, 16, 5, m, 4).double()
            y = torch.tensor([[1., 0., 1., 0., -1., 0.]], dtype=torch.double).expand(4, -1)
            proof = torch.zeros_like(self.x['mask'])
            proof[:, 2, 0] = True
            l, _, n = objective(model, self.x, y, proof, 2, None)
            l.backward()
            self.assertTrue(l.isfinite())
            self.assertEqual(int(n[0]), 8)
            self.assertGreaterEqual(int(n[1]), 4)
            if m != 'geo':
                self.assertGreater(float(model.gate.weight.grad.norm()), 0)
            row = propose(model, self.x, m, 'c5')
            self.assertEqual(row['after'].shape, (4, 2, 3, 9))
            self.assertTrue((row['after'] <= row['risk'][..., None]).all())
            self.assertEqual(row['conditional'].shape, (4, 2, 3, 9, 9))

    def test_proof_stops(self):
        y = torch.ones(4, 6, dtype=torch.double)
        l, _, count = objective(Response(2, 16, 5, 'early', 4).double(), self.x,
                                y, self.x['mask'], 2, None)
        self.assertTrue(l.isfinite())
        self.assertEqual(count.tolist(), [24, 0, 0])

    def test_binary_reply(self):
        r = torch.tensor([0., 1., 2.], dtype=torch.double)
        q = torch.tensor([0., -1., 1.], dtype=torch.double)
        p = r.sigmoid()
        torch.testing.assert_close(posterior(r, q).sigmoid(), p*(1-q.sigmoid())/(1-p*q.sigmoid()))

    def test_difference_is_directional(self):
        r = torch.tensor([[3., 0.], [-1., -2.]])
        y = torch.tensor([[1, 0], [0, 0]])
        moves = torch.ones(2, 2, 2)
        _, _, loss = comparisons(r, y, moves, 2)
        torch.testing.assert_close(loss, F.softplus(torch.tensor(-2.)))
