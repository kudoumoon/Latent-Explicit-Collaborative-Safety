import unittest
import numpy as np
import torch
from experiments.E4_67C26_update import segments as s


class SegmentTests(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(11)
        bank = torch.randn(4, 3, 9, 34, dtype=torch.float64)
        state = torch.rand(4, 3, 9) > .5
        proof = torch.rand(4, 3, 9).cummax(1).values > .9
        for kind in (True, False):
            m = s.Prefix(kind).double()
            risk, sites, source, gl = m(bank, state)
            self.assertEqual(sites.shape, (4, 3, 10, 9))
            for length in [1, 2]:
                short = m(bank[:, :length], state[:, :length])
                for part, full in zip(short, (risk, sites, source, gl)):
                    torch.testing.assert_close(part, full[:, :length])
            if kind:
                self.assertTrue((risk.diff(dim=1) >= 0).all())
            self.assertTrue((sites[:, :, 1:].diagonal(dim1=2, dim2=3) < -9900).all())
            torch.testing.assert_close(risk[:, :, 0], m(bank, ~state)[0][:, :, 0])
            cost = s.loss(m, bank, state & ~proof, proof)
            cost.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_first(self):
        support = torch.tensor([[[False, True], [True, True], [True, True]]])
        self.assertEqual(s.first(support).tolist(), [[[False, True], [True, False], [False, False]]])

    def test_train_save(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        rng = np.random.default_rng(6)
        bank = torch.from_numpy(rng.normal(size=(4, 3, 9, 34)))
        zero = torch.zeros((4, 3, 9), dtype=torch.bool)
        with TemporaryDirectory() as path, patch.object(s, 'EPOCHS', 1):
            _, r = s.learn(Path(path)/'state.pt', True, bank, zero, zero)
            self.assertEqual(len(r['losses']), 1)
