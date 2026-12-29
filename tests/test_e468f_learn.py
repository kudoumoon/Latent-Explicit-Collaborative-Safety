import unittest
import numpy as np
import torch
from experiments.E4_68F_relations.model import Relation, MODES, geometry, objective
from experiments.E4_68F_relations.learn import fold_ids


class Relations(unittest.TestCase):
    def test_folds(self):
        for fold in range(4):
            tr, te = fold_ids(fold)
            self.assertFalse(set(tr//3) & set(te//3))
            self.assertEqual(len(np.unique(np.r_[tr, te])), 39)

    def test_current(self):
        d = torch.ones(2, 49, 30, 52)
        d[1, :-1] *= 1.2
        a = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]]]).expand(2, -1, -1)
        k = torch.eye(3).expand(2, -1, -1)
        c = torch.eye(4).expand(2, 49, -1, -1)
        obs = geometry(d, d > 0, c, k, a, True)
        self.assertTrue(all(torch.equal(x[0], x[1]) for x in obs))

    def test_permutation_and_empty_support(self):
        torch.manual_seed(1)
        x = torch.randn(3, 5, 7, 16)
        h = torch.randn(3, 5, 7, 12)
        args = [torch.randn(3, 4, 4), torch.randn(3, 4, 35), torch.rand(3, 4, 35)]
        for name in MODES:
            net = Relation(name, 12)
            fields = args + [torch.randn(3, 4)] if name.startswith('sweep') else args
            r, s, p = net(h, (x, *fields))
            other = net(h, (x, *(q.flip(1) for q in fields)))
            for v, w in zip((r, s, p), other):
                torch.testing.assert_close(v.flip(1), w)
            labels = (torch.zeros_like(r), torch.zeros_like(s, dtype=torch.bool),
                      -torch.ones_like(p))
            loss, parts = objective((r, s, p), labels, True)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and (parts[1:] == 0).all())

    def test_log_mass(self):
        from experiments.E4_68F_relations.model import correction
        q = torch.randn(3, 34, 10)
        shift = torch.randn(3, 34, 1)
        torch.testing.assert_close(correction(q+shift, q), shift.squeeze(-1))
        torch.testing.assert_close(correction(q.repeat(1, 1, 2), q.repeat(1, 1, 2)),
                                   torch.zeros(3, 34))

    def test_sweep_affects_risk_not_proposals_at_fixed_weights(self):
        net = Relation('sweep', 12)
        orig = Relation('future', 12)
        orig.load_state_dict(net.state_dict())
        h = torch.randn(3, 5, 7, 12)
        inputs = (torch.randn(3, 5, 7, 16), torch.randn(3, 4, 4),
                  torch.randn(3, 4, 35), torch.rand(3, 4, 35))
        g = torch.randn(3, 4)
        a, b, c = orig(h, inputs)
        x, y, z = net(h, inputs+(g,))
        torch.testing.assert_close(a+g, x)
        torch.testing.assert_close(b, y)
        torch.testing.assert_close(c, z)
