import unittest
import torch

from experiments.E4_68G_relations.model import Event
from experiments.E4_68J_evidence.model import ARMS, Evidence, marginal, grounding, objective


def tiny():
    torch.manual_seed(6801)
    b, t, a, n = 3, 5, 4, 9
    h = torch.randn(b, t, n, 16)
    idx = torch.randint(0, n, (b, t, n, 4), dtype=torch.int32)
    w = torch.full(idx.shape, .2)
    x = (torch.randn(b, t, n, 16), torch.randn(b, a, 4), torch.randn(b, a, t*n),
         torch.rand(b, a, t*n), torch.randn(b, a), idx, w)
    return h, x


class TestEvidence(unittest.TestCase):
    def test_marginal_identities(self):
        s, v = torch.randn(9, 13), torch.randn(9, 13)
        r = marginal(s, v)
        torch.testing.assert_close(r.sigmoid(), (s.softmax(-1)*v.sigmoid()).sum(-1))
        torch.testing.assert_close(marginal(s+4, -v), -r)
        torch.testing.assert_close(marginal(s, v*0+200), torch.full((9,), 200.))

    def test_local(self):
        y = torch.zeros(3, 2)
        t = torch.tensor([[[1], [0]], [[0], [-1]], [[-1], [-1]]])
        v = torch.zeros_like(t, dtype=torch.float32, requires_grad=True)
        loss, counts = grounding(v, t, y)
        self.assertEqual(counts.tolist(), [1, 2, 1, 1])
        loss.sum().backward()
        self.assertTrue((v.grad[t == -1] == 0).all() and (v.grad[t == 1] < 0).all())
        y[0, 0] = 1
        self.assertEqual(grounding(v, t, y)[1][-1].item(), 0)

    def test_frozen_reader_and_equivariance(self):
        h, x = tiny()
        ref = Event('early', channels=16)
        for design in ARMS.values():
            model = Evidence(design, channels=16)
            model.load_state_dict(ref.state_dict())
            out = model(h, x)
            if design == ARMS['replay']:
                for a, b in zip(ref(h, x), out):
                    torch.testing.assert_close(a, b, atol=0., rtol=0.)
            other = model(h, tuple(a.flip(1) if i in range(1, 5) else a for i, a in enumerate(x)))
            torch.testing.assert_close(other[0], out[0].flip(1))
            y = (torch.rand(3, 4) > .5).float()
            target = y, out[1] > 1., torch.randint(-1, 2, (3, 4, 9)), out[3] > 0
            value, _ = objective(out, target, design)
            value.backward()
            self.assertTrue(torch.isfinite(model.fields.weight.grad).all())
