import unittest
import torch
from experiments.E4_68M_relations.model import (ARMS, SourceRelation, objective,
                                               state_logprob, statistics)


class Model(unittest.TestCase):
    def test_distribution(self):
        f = torch.tensor([1., -3., -50., 50.])
        a = torch.tensor([[-3., 2.], [2., -5.], [20., 4.], [-35., 4.]])
        p = state_logprob(f, a)
        u, m = statistics(p)
        p = p.exp()
        torch.testing.assert_close(p.sum(-1), torch.ones_like(f))
        torch.testing.assert_close(p[:, 1]+p[:, 3], f.sigmoid())
        torch.testing.assert_close(m.sigmoid(), p[:, 2:].sum(-1))
        torch.testing.assert_close(u.sigmoid(), p[:, 1:].sum(-1))
        self.assertTrue((u >= f-1.e-5).all())
        torch.testing.assert_close(statistics(state_logprob(f, a*torch.tensor([1., 0.])))[0], u)

    def test_source_path(self):
        torch.manual_seed(1)
        b, a, t, n = 3, 5, 5, 6
        h = torch.randn(b, t, n, 12)
        inp = (torch.randn(b,t,n,16), torch.randn(b,a,4), torch.randn(b,a,t*n),
               torch.rand(b,a,t*n), torch.randn(b,a), torch.randn(b,a),
               torch.rand(b,a,4,n), torch.full((b,t,n,4), -1, dtype=torch.int32),
               torch.zeros(b,t,n,4))
        code = torch.arange(b*a).reshape(b,a) % 4
        labels = ((code > 0).float(), torch.zeros(b,a,t,n, dtype=torch.bool),
                  torch.full((b,a,n), -1), code)
        for arm in ARMS:
            net = SourceRelation(arm, channels=12, width=8)
            out = net(h, inp)
            loss, stats = objective(out, labels, arm)
            self.assertEqual(float(stats[-2:].sum()), 0.)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()
                                if p.grad is not None))
            edited = net(h.flip(0), inp)
            torch.testing.assert_close(out['fixed'], edited['fixed'])
            if arm == 'geometry':
                torch.testing.assert_close(out['risk'], edited['risk'])
            else:
                self.assertGreater(float(net.hy[0].weight.grad.norm()), 0.)
