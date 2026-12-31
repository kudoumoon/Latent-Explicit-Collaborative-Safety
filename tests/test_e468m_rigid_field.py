import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import rigid_field as rf, rigid_fit as fit


class RigidMotionTest(unittest.TestCase):
    def test_plane_inverse_change_of_coordinates(self):
        x = torch.tensor([[[1., 0., 0.], [2., 0., 0.], [1., 2., 0.], [2., 3., 0.]]])
        rotation = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        offset = torch.tensor([.2, .4, 0.])
        d = x @ rotation + offset - x
        weights = torch.tensor([[[2., 3., 1., 1.]]])
        val = rf.solve(x, d[:, None], weights, weights > 0)
        torch.testing.assert_close(val.past[:, 0], d)
        torch.testing.assert_close(x-val.inverse[:, 0], (x-offset) @ rotation.T)
        torch.testing.assert_close(val.rotation[0, 0].float(), rotation)
        self.assertLess(val.residual.item(), 1.e-12)
        self.assertFalse(torch.allclose(val.inverse[:, 0], d))
        flip = x[..., :2].neg()
        x2 = torch.cat([flip, x[..., 2:]], -1)
        val2 = rf.solve(x, (x2-x)[:, None], weights, weights > 0)
        self.assertAlmostEqual(torch.linalg.det(val2.rotation).item(), 1.)

    def test_reflection_and_nonidentifiability(self):
        x = torch.tensor([[[1., 0., 0.], [2., 0., 0.], [1., 2., 0.], [2., 3., 1.]]])
        reflected = x.clone()
        reflected[..., 2] *= -1.
        w = torch.ones(1, 1, 4)
        val = rf.solve(x, (reflected-x)[:, None], w, w > 0)
        self.assertAlmostEqual(torch.linalg.det(val.rotation).item(), 1.)
        self.assertGreater(val.residual.item(), 0.)
        w[:, :, 2:] = 0
        with self.assertRaisesRegex(ValueError, 'non-identifiable'):
            rf.solve(x, (reflected-x)[:, None], w, w > 0)

    def test_empty_no_match_and_no_leak_across_histories(self):
        torch.manual_seed(14)
        b, n, k = 3, 9, 4
        g = torch.randn(b, 3, n, k, 8)
        q = torch.randn(b, 2, n, k, 3)
        obs = rf.Edges(g, q, q.roll(1, 2), torch.ones(b, 3, n, k, dtype=torch.bool),
                       torch.randn(b, 3, n, k, 3))
        obs.visibility[0, 1, 1] = False
        model = rf.RigidField('hy')
        s, x = torch.randn(b, n), torch.randn(b, n, 3)
        v = model(obs, s, x, np.arange(b))
        self.assertFalse(v.available[0, 1, 1])
        self.assertEqual(float(v.point[0, 1, 1].detach().abs().sum()), 0.)
        loss = rf.terms(v, torch.ones(b, n, dtype=torch.bool), torch.zeros_like(v.point))
        loss.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        sub = model(obs, s, x, [2, 0])
        torch.testing.assert_close(sub.inverse, v.inverse[[2, 0]])
        # Only the first two timestamps use HY, with no t=44 for t=42.
        changed = model(obs, s, x, np.arange(b), override=torch.zeros_like(q))
        torch.testing.assert_close(v.past[:, 2], changed.past[:, 2])
        self.assertFalse(torch.allclose(v.past[:, 0], changed.past[:, 0]))

    def test_sweep_reordering_and_masking(self):
        from types import SimpleNamespace
        x = torch.tensor([[[.35, 0., 0.], [.39, .01, 0.]]])
        b = SimpleNamespace(xyz=x, plane=torch.diag(torch.tensor([1., 1., 0.]))[None],
                            action=torch.tensor([[[.4, 0., 0.], [0., .4, 0.]]]))
        valid, source = torch.tensor([[True, False]]), torch.zeros(1, 2)
        d = torch.zeros(1, 3, 2, 3)
        first = rf.support(b, source, d, valid)
        self.assertEqual(first.tolist(), [[[.5, 0.], [0., 0.]]])
        b.action = b.action.flip(1)
        torch.testing.assert_close(first.flip(1), rf.support(b, source, d, valid))

    def test_fit_collection_heldout_unchanged(self):
        torch.manual_seed(15)
        rows = {m+'_support': torch.rand(8, 4, 2) for m in rf.MODES}
        y = np.tile(np.arange(4), (8, 1))
        tr, te = np.arange(5), np.arange(5, 8)
        a, b = {}, {}
        fit.collect(dict(rows), a, tr, te, y)
        y[te] = 0
        fit.collect(dict(rows), b, tr, te, y)
        for key in a:
            np.testing.assert_array_equal(a[key][te], b[key][te])
