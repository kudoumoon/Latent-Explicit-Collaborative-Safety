import unittest

import torch
from experiments.E4_68A_relation import relation, train


class Relation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        self.x = torch.randn(6, 9, 4, 2, 2, 8, dtype=torch.double)
        self.a = torch.randn(6, 3, 9, 12, dtype=torch.double)
        self.r = torch.zeros(6, 3, 9, dtype=torch.bool)
        self.model = relation.Reader(dim=8).double()

    def test_prefix(self):
        a = train.forecast(self.model, self.x, self.a)
        b = train.forecast(self.model, self.x[:1], self.a[:1, :1])
        for k in a:
            torch.testing.assert_close(a[k][:1, :1], b[k], rtol=0., atol=1e-12)

    def test_independent_branches(self):
        a = self.model(self.x, self.a, self.r)
        self.r[..., 4] = True
        b = self.model(self.x, self.a, self.r)
        for x, y in zip(a[:4], b[:4]):
            self.assertTrue(torch.equal(x[:, :, :5], y[:, :, :5]))
            self.assertTrue(torch.equal(x[:, :, 6:], y[:, :, 6:]))
        self.assertTrue((b[1][:, :, 5, 4] == -1e4).all())
        self.assertFalse(torch.equal(a[0][:, :, 5], b[0][:, :, 5]))

    def test_single_block(self):
        m = relation.Reader('b33', 8).double()
        x = m.observe(self.x, self.a)
        self.x[..., 0, :] *= 3
        self.assertTrue(torch.equal(m.observe(self.x, self.a), x))

    def test_training(self):
        proof = self.r.clone()
        proof[0, 1:, 2] = True
        proof[0, 2, 5] = True
        self.assertEqual(int(relation.first(proof).sum()), 2)
        self.a[..., 6] = 0
        stat = train.stats(self.x, self.a)
        x, a = train.normalize(self.x, self.a, stat)
        train.fit(self.model, (x, a, self.r, proof), 6801, epochs=2)
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name)

    def test_site_permutation(self):
        order = torch.randperm(9)
        a = self.model(self.x, self.a, self.r)
        b = self.model(self.x[:, order], self.a[:, :, order], self.r[:, :, order])
        torch.testing.assert_close(a[0][:, :, 0], b[0][:, :, 0])
        torch.testing.assert_close(a[1][:, :, 0, order], b[1][:, :, 0])
