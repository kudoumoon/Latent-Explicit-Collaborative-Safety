import unittest
import torch

from experiments.E4_67C25_response import network
from experiments.E4_67C26_update import factor as f


class Objectives(unittest.TestCase):
    def test_identical_ablation(self):
        torch.manual_seed(9)
        x = dict(h=torch.randn(3, 4, 1, 64), moves=torch.randn(3, 2, 2),
                 mask=torch.ones(3, 2, 4, dtype=torch.bool), geo=torch.randn(3, 2, 4, 3),
                 segment=torch.rand(3, 2, 4, 4), index=torch.arange(4).expand(3, 2, 4))
        y = torch.tensor([[1., 0.], [0., 0.], [1., -1.]])
        proof = torch.zeros_like(x['mask'])
        proof[0, 0, :2] = True
        for mode in ('early', 'late'):
            a, b = network.Response(1, 64, 3, mode), f.Factor(1, 64, 3, mode)
            b.load_state_dict(a.state_dict())
            for draw in (None, torch.rand(3, 2, 4)):
                params = (x, y, proof, 3, draw)
                loss = network.objective(a, *params)[0]
                base = f.objective(b, *params, weight=0.)[0]
                self.assertEqual(loss.item(), base.item())
                self.assertGreater(f.objective(b, *params)[0].item(), base.item())
                for m, v in ((a, loss), (b, base)):
                    m.zero_grad()
                    v.backward()
                for l, r in zip(a.parameters(), b.parameters()):
                    torch.testing.assert_close(l.grad, r.grad)

    def test_stride(self):
        model = f.Factor(1, 64, 3, 'stride').double()
        x = torch.randn(1, 3, 1, 64, dtype=torch.float64)
        coeff = torch.randn(1, 1, 3, 4, dtype=torch.float64)
        target = model.projection[0](x[:, None, :, 0]*(1+coeff @ model.basis[0].repeat(1, 2)))
        observed = model.project(x, torch.arange(3).view(1, 1, 3), coeff)
        torch.testing.assert_close(target, observed)

    def test_set(self):
        yes = torch.tensor([[True, False, True], [False, False, False]])
        score = torch.ones(2, 3, requires_grad=True)
        loss = f.set_loss(score, yes, torch.ones_like(yes))
        self.assertAlmostEqual(loss.item(), .405465108, places=5)
        loss.backward()
        self.assertTrue((score.grad[1] == 0).all())
        self.assertLess(score.grad[0, 0], 0)

    def test_one_group_and_reload(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        rng = np.random.default_rng(11)
        x = dict(h=rng.normal(size=(3, 4, 1, 64)), moves=np.ones((3, 2, 2)),
                 mask=np.ones((3, 2, 4), bool), geo=rng.normal(size=(3, 2, 4, 3)),
                 segment=rng.uniform(size=(3, 2, 4, 4)), index=np.tile(np.arange(4), (3, 2, 1)))
        y = np.array([[1, 0], [0, 0], [1, -1]])
        proof = np.zeros_like(x['mask'])
        proof[0, 0, 0] = True
        with TemporaryDirectory() as d, patch.object(f, 'EPOCHS', 2):
            model, trace = f.learn(Path(d)/'fixture.pt', x, y, proof,
                                   np.arange(3)[None], 'stride', 'cpu', 4, 2401)
            self.assertEqual(len(trace['losses']), 2)
            out = f.fit.propose(model, f.train.batch(x, [0], 'cpu'), 'stride', 'cf')
            self.assertEqual(out['idx'].shape, (1, 2, 4))
