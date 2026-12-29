import unittest
import torch
from experiments.E4_68G_relations.align import Pair, K, DIM, window, labels, select, make_edges, N


class PairTests(unittest.TestCase):
    def test_geometry_has_no_hy_path(self):
        x = torch.randn(4, K, DIM, requires_grad=True)
        mask = torch.ones(4, K, dtype=torch.bool)
        net = Pair(False)
        net(x, mask).sum().backward()
        self.assertEqual(float(x.grad[..., -3:].abs().sum()), 0.)

    def test_mask_and_window(self):
        addr, *_ = window('cpu')
        ids = addr[:2]
        valid = ids >= 0
        valid[1] = False
        q = labels(torch.tensor([0, 1]), ids, valid)
        self.assertEqual(q.tolist(), [K//2, K])
        logits = torch.zeros(2, K+1)
        logits[:, :-1].masked_fill_(~valid, -10000.)
        a, w = select(logits, ids, valid)
        self.assertTrue((a[1] == -1).all())
        self.assertEqual(float(w[1].sum()), 0.)
        self.assertTrue((w[0] > 0).all())

    def test_pair_features(self):
        torch.manual_seed(68)
        h = torch.randn(5, N, 12)
        z = torch.ones(5, N)
        m = z.bool()
        m[0, 0] = False
        x, ok = make_edges(h, z, m, *window('cpu'))
        self.assertEqual(x.shape, (5, N, K, DIM))
        self.assertEqual(int(ok[0, 0].sum()), 0)
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue((x[4, :, K//2, 0] == 1).all())
