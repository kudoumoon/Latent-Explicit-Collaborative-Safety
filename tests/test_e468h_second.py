"""H3. Synthetic information boundary and marginal-benefit checks."""
import unittest

import numpy as np
import torch

from experiments.E4_68H_relations import complement as c


class Second(unittest.TestCase):
    def setUp(self):
        self.book = {k: np.zeros((39, 34, 4, 2), bool)
                     for k in ('hit', 'refute', 'unknown', 'fresh_old')}
        self.book['drop'] = np.zeros((39, 34, 4, 2, 2), bool)

    def test_unpaid(self):
        rows = np.arange(3, 10)
        self.book['drop'][3, 5, 0, 1, 0] = True
        paid = c.receipts(self.book, rows, [0], 'cpu')
        self.assertTrue(paid[0, 5, 0, 9])
        self.assertEqual(paid.shape, (7, 34, 1, 10))
        for v in self.book.values():
            v[:, :, 1:] = True
        self.assertTrue(torch.equal(paid, c.receipts(self.book, rows, [0], 'cpu')))
        all_rows = c.receipts(self.book, rows, [0, 1, 2, 3], 'cpu')
        self.assertTrue(torch.equal(paid, all_rows[:, :, :1]))

    def test_pairs(self):
        t = torch.tensor([False, True, False, True])
        result = c.complement(t)
        self.assertEqual(result.sum(), 4)
        self.assertTrue(result[2, 1] and not result[1, 2])
        self.assertFalse(result.diag().any())
        self.assertTrue(np.array_equal(c.independent(t.numpy()[None, None].astype(float)),
                                       [[[1., 0., 1.]]]))

    def test_marginal_and_joint(self):
        torch.manual_seed(42)
        net = c.Complement(5)
        x = torch.randn(2, 34, 4, 2, 5)
        paid = torch.randn(2, 34, 1, 10)
        a = net(x, [0], paid, 'reply')
        self.assertEqual(a.shape, (2, 34, 1, 4))
        self.assertFalse(torch.equal(a, net(x, [0], -paid, 'reply')))
        self.assertTrue(torch.equal(net(x, [0], paid, 'before'), net(x, [0], -paid, 'before')))
        b = net(x, [0, 1, 2, 3], paid.expand(-1, -1, 4, -1), 'reply')
        self.assertTrue(torch.allclose(a, b[:, :, :1]))
        self.assertEqual(net(x, [0], paid, 'independent').shape, (2, 34, 4))
        y = torch.rand(2, 34, 4) > .5
        z = torch.nn.functional.binary_cross_entropy_with_logits(b, c.complement(y).float(),
                                                               reduction='none')
        loss = z[..., ~torch.eye(4, dtype=torch.bool)].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(net.embed[0].weight.grad).all())
