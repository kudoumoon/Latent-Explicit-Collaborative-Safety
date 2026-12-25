import unittest

import numpy as np
import torch

from experiments.E4_67C7C_relations.predict import (
    ARMS, USE, FITS, close, design, new_state, objective, read_pair)


class TestReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4674)
        bins = rng.integers(0, 7, (34, 390, 8))
        bins[1] = 0
        bins[:, 200:] = 0
        count = np.zeros((34, 390), dtype=int)
        count[0, 0] = 1
        count[0, 1] = 2
        cls.row = dict(d=bins, cmd=rng.normal(size=(34, 4)),
                       G=rng.normal(size=(390, 16)), H=rng.normal(size=(390, 12)),
                       y=dict(count=count, labels=np.array(['BLOCK']+['FREE']*33)))
        cls.x = {k: torch.from_numpy(cls.row[k]) for k in ('G', 'H')}
        cls.d = design([cls.row], ['a'], False)

    def test_training_matches_inference(self):
        rng = np.random.default_rng(4)
        for k in FITS:
            p = new_state(k, self.x)
            with torch.no_grad():
                for v in p.values():
                    v.add_(torch.tensor(rng.normal(0, .2, v.shape)))
            r, l, _ = objective(k, p, self.x, self.d)
            state = {key: val.detach().numpy() for key, val in p.items()}
            y, s, a, d = read_pair(k, state, self.row, self.row, linear=k == 'linear')
            loss = np.logaddexp(0., y[USE])
            loss[0] -= y[0]
            close(r.item(), loss.mean())
            close(l.item(), np.logaddexp.reduce(s[0])-s[0, :2].mean()-np.log(2))
            if k == 'tied':
                close(a+d, s)

    def test_gradient_route(self):
        for k in ('shared', 'independent'):
            p = new_state(k, self.x)
            risk, loc, _ = objective(k, p, self.x, self.d)
            for loss, side, other in ((risk, 'r', 'e'), (loc, 'e', 'r')):
                own = p['H'] if k == 'shared' else p[side+'H']
                grad, cross = torch.autograd.grad(loss, (own, p[other+'G']),
                                                  allow_unused=True, retain_graph=True)
                self.assertGreater(grad.abs().sum().item(), 0)
                self.assertIsNone(cross)
                if k == 'independent':
                    self.assertIsNone(torch.autograd.grad(loss, p[other+'H'], allow_unused=True,
                                                          retain_graph=True)[0])

    def test_shift_and_linear(self):
        p = new_state('shared', self.x)
        w = {k: v.detach().numpy() for k, v in p.items()}
        w['H'][0] = np.arange(8)
        x = read_pair('shared', w, self.row, self.row)
        y = read_pair('shared', w, self.row, self.row, linear=True)
        self.assertTrue(np.all(x[0][USE] >= y[0][USE]-1e-11))
        close(x[1], y[1])
        self.assertFalse(np.array_equal(x[1], read_pair('shared', w, self.row, self.row, 13)[1]))
