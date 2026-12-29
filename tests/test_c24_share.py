import unittest
import numpy as np
import torch
from experiments.E4_67C24_reader.model import Reader, mass, objective
from experiments.E4_67C24_reader.share import mass_score


class ShareTest(unittest.TestCase):
    def test_duplicate_sites_preserve_total(self):
        u = torch.tensor([[0., 0.]], dtype=torch.double)
        z = torch.zeros(1, 2, 3, dtype=torch.double)
        mask = torch.tensor([[[True, False, False], [True, True, True]]])
        r, _ = mass(u, z, mask)
        np.testing.assert_allclose(torch.sigmoid(r).numpy(), 2/3)
        np.testing.assert_allclose(mass_score(r.numpy(), z.numpy(), mask.numpy()), 1/3)

    def test_target_equal_shares_and_excluded_stop(self):
        m = Reader(2, 3, 4, share=True).double()
        x = dict(h=torch.zeros(1, 4, 2, 3, dtype=torch.double),
                 segment=torch.zeros(1, 4, 3, 4, dtype=torch.double),
                 moves=torch.ones(1, 4, 2, dtype=torch.double),
                 geo=torch.zeros(1, 4, 3, 4, dtype=torch.double),
                 mask=torch.ones(1, 4, 3, dtype=torch.bool),
                 index=torch.zeros(1, 4, 3, dtype=torch.long))
        x['mask'][:, -1] = False
        y = torch.tensor([[1, 0, 1, -1]], dtype=torch.double)
        proof = torch.zeros_like(x['mask'])
        proof[0, 0, :2] = True
        loss, _ = objective(m, x, y, proof, 1, 0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertTrue(all(p.grad is None for p in m.revisit.parameters()))
