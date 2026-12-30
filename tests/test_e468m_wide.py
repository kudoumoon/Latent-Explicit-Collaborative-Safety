"""Synthetic events guard the expansion contrast without accessing training data."""
import unittest

import numpy as np
import torch

from experiments.E4_68M_relations.wide import schedule, auxiliary, DOSES
from experiments.E4_68M_relations.model import comparisons


class Expansion(unittest.TestCase):
    def test_exposure(self):
        g = np.repeat(np.arange(49), [3]*13 + [4]*9 + [3]*27)
        masks = dict(core=g < 10, remote=(g < 10) | (g >= 25), all=(g < 10) | (g >= 13))
        for seed in (6801, 6802, 6803):
            runs = schedule(g, masks, seed, 1)
            self.assertEqual(tuple(runs), DOSES)
            used = []
            for (c, a), (r, b), (s, d) in zip(*runs.values(), strict=True):
                self.assertTrue(np.array_equal(c, r) and np.array_equal(c, s))
                self.assertEqual(len(set(g[c])), 3)
                self.assertTrue(np.array_equal(b, d if g[d[0]] >= 25 else a))
                self.assertTrue(np.array_equal(d, np.flatnonzero(g == g[d[0]])))
                used.append(g[d[0]])
            self.assertEqual(sorted(used), list(range(13, 49)))

    def test_balanced_history_gradients(self):
        y = torch.tensor([[1., 0., 1.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])
        r = (.9*y-.3).requires_grad_()
        loss, v = auxiliary(r, y)
        loss.backward()
        self.assertTrue((r.grad.abs().sum(1) > 0).all())
        self.assertGreater(float(auxiliary(-r, y)[1][2]), float(v[2]))
        torch.testing.assert_close(auxiliary(r[:3], y[:3])[1][2], comparisons(r[:3], y[:3]))
        order = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(auxiliary(r[order], y[order])[1], v)
        self.assertTrue(torch.equal(auxiliary(r, 0*y)[1][1:], torch.zeros(2)))
