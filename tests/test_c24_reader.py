import unittest
import torch
from experiments.E4_67C24_reader.model import Reader, objective, rank


class TestReader(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        self.model = Reader(2, 7, 5).double()
        self.b = dict(h=torch.randn(3, 5, 2, 7, dtype=torch.double),
                      index=torch.arange(5).expand(3, 2, 5),
                      geo=torch.randn(3, 2, 5, 5, dtype=torch.double),
                      moves=torch.eye(2, dtype=torch.double).expand(3, 2, 2),
                      segment=torch.rand(3, 2, 5, 4, dtype=torch.double),
                      mask=torch.ones(3, 2, 5, dtype=torch.bool))

    def test_both_paths_receive_supervision(self):
        r, z, _ = self.model(**self.b)
        for t in (r, z):
            gradients = torch.autograd.grad(t.sum(), [m.weight for m in self.model.streams],
                                            retain_graph=True)
            self.assertTrue(all(g.abs().sum() > 0 for g in gradients))

    def test_mask_and_missing(self):
        self.b["mask"][0] = False
        self.b["mask"][:, :, 4] = False
        r, z, state = self.model(**self.b)
        self.assertTrue(torch.equal(z, self.model.conditional(z, state, torch.zeros_like(z).bool())))
        idx = rank(self.model, z, state, self.b["mask"], 4)
        self.assertTrue((idx[0] == -1).all())
        self.assertTrue((idx[1:].sort(-1).values == torch.arange(4)).all())
        self.b["h"][:, 4] *= 1000.
        r2, z2, _ = self.model(**self.b)
        torch.testing.assert_close(r, r2)
        torch.testing.assert_close(z[..., :4], z2[..., :4])

    def test_no_proof_still_trains(self):
        y = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]], dtype=torch.double)
        loss, _ = objective(self.model, self.b, y, torch.zeros_like(self.b["mask"]), 3, 0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(self.model.risk[-1].weight.grad.abs().sum(), 0.)

    def test_permutation(self):
        r, z, _ = self.model(**self.b)
        v = {k: t.flip(2) if k in ("mask", "index", "segment", "geo") else t
             for k, t in self.b.items()}
        r2, z2, _ = self.model(**v)
        torch.testing.assert_close(r, r2)
        torch.testing.assert_close(z, z2.flip(2))
