import unittest
import torch
from experiments.E4_68M_relations import optional_link as op


class Optional(unittest.TestCase):
    def test_nearest_valid(self):
        d = torch.zeros((3, 2, 3), dtype=torch.double)
        d[1:, 0, 2] = .0201
        v = torch.tensor([[True, True], [True, False], [True, True]])
        self.assertEqual(op.proximity(d, torch.zeros(3, 3), v).tolist(), [True, False, True])

    def test_missing_mass(self):
        x = torch.ones((3, 2, 1), dtype=torch.double)
        ok = torch.tensor([[True, True], [True, False], [False, False]])
        a, b = op.optional(x, ok)
        w = torch.tensor([0., 0.], dtype=torch.double)
        c, prob = op.project(x, ok, w)
        q = (a @ w).masked_fill(~b, -torch.inf).softmax(-1)
        torch.testing.assert_close(q[:, :-1], c*prob[:, None])
        torch.testing.assert_close(1.-q[:, -1], prob)
        self.assertEqual(c[1, 0].item(), 1.)
        self.assertEqual(c[2].sum().item(), 0.)

    def test_relay_excludes_self_and_null(self):
        x = torch.zeros((4, 3), dtype=torch.double)
        index = torch.tensor([[0, 1], [1, 0], [2, -1], [3, 0]])
        p = torch.tensor([[.25, .5, .2, 0.]], dtype=torch.double)
        d = torch.tensor([[[0.], [1.], [2.], [0.]]], dtype=torch.double)
        f, q = op.relay(x, p > 0, d, p, index, torch.tensor([.5]))
        self.assertEqual(q[0, :, 0].tolist(), [.75, .5, 2., 0.])
        self.assertEqual(f[0, :, 0].tolist(), [.5, .5, 2., 0.])
