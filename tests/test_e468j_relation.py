import unittest
import torch

from experiments.E4_68J_evidence.relation import MODES, Competition, association, objective


class Rival(unittest.TestCase):
    def test_marginals(self):
        s = torch.zeros(1, 1, 2)
        v = torch.tensor([[[1., -1.]]])
        m = torch.tensor([[[[1., 0.], [0., 0.]]]])
        peak, value, common = association(s, v, m)
        self.assertTrue(value[0, 0, 0] > 0)
        torch.testing.assert_close(value, -association(s, v, m.flip(-1))[1])
        self.assertEqual(common.item(), 0.)
        self.assertEqual(peak[0, 0, 1], 0.)

    def test_competing(self):
        torch.manual_seed(12)
        b, t, a, n = 3, 5, 4, 9
        h = torch.randn(b, t, n, 16)
        idx = torch.randint(0, n, (b, t, n, 4), dtype=torch.int32)
        w = torch.full(idx.shape, .2)
        x = (torch.randn(b, t, n, 16), torch.randn(1, a, 4).expand(b, -1, -1),
             torch.randn(b, a, t*n), torch.rand(b, a, t*n), torch.zeros(b, a),
             torch.ones(b, a), torch.rand(b, a, 4, n), idx, w)
        for arm in MODES:
            model = Competition(arm, channels=16)
            out = model(h, x)
            self.assertTrue((out[0] >= out[6]).all())
            torch.testing.assert_close(out[6], out[6][:1].expand_as(out[6]))
            torch.testing.assert_close(out[6], model(h.flip(0), x)[6])
            if arm == 'sever':
                torch.testing.assert_close(out[0], out[8])
            source = (torch.rand(b, a, 2) > .5).float()
            labels = (source.amax(-1), out[1] > 1., torch.randint(-1, 2, (b, a, n)),
                      out[3] > 0, source)
            value, _ = objective(out, labels, arm)
            value.backward()
            self.assertTrue(torch.isfinite(model.fields.weight.grad).all())

    def test_subnormal_nonzero_motion(self):
        m = torch.tensor([1e-39] + [0.]*7).view(1, 1, 1, 8)
        s = torch.ones(1, 1, 8, requires_grad=True)
        peak, local, _ = association(s, s.clone(), m)
        self.assertTrue(peak.item() > 0.)
        torch.testing.assert_close(local, torch.ones_like(local).tanh())
        (peak * local).sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all())
