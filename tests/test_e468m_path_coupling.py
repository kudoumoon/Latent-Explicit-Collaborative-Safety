"""Synthetic checks of M43 path semantics against direct enumeration."""
from itertools import product
import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import path_coupling as pc


class Coupling(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(33)
        self.nodes = torch.tensor(rng.normal(size=(20, 3, 4, 3))*.15)

    def test_atom(self):
        d = self.nodes.numpy().copy()
        d[..., 2] = 0.
        p = np.broadcast_to([0., .1, .55, .35], d.shape[:-1])
        b = pc.bins(d, p)
        np.testing.assert_allclose(b, np.repeat((d*p[..., None]).sum(2, keepdims=True),
                                               4, axis=2), atol=1.e-14)

    def test_recover(self):
        d = self.nodes.numpy()
        p = np.broadcast_to([.25, .12, .38, .25], d.shape[:-1])
        b = pc.bins(d, p)
        np.testing.assert_allclose(b.mean(-2), (d*p[..., None]).sum(2), atol=1.e-14)
        self.assertTrue((np.diff(b[..., 2], axis=2) >= -1.e-14).all())

    def test_sweep(self):
        point = self.nodes[:, 0, 0]+.2
        plane = torch.eye(3, dtype=torch.double)
        plane[1, 1] = 0.
        action = self.nodes[:7, 0, 0].clone()
        action[:, 1] = 0.
        paths = pc.trajectory_hits(point, self.nodes, plane, action)
        self.assertEqual(paths.shape, (7, 20, 64))
        self.assertTrue(paths.any() and not paths.all())
        for j, ix in enumerate(product(range(4), repeat=3)):
            delta = self.nodes[:, np.arange(3), list(ix)].transpose(0, 1)
            m = pc.al.mm.clearance(point[None], delta[None], plane[None], action[None])[0]
            self.assertTrue(torch.equal(m < -.001, paths[..., j]))

    def test_extrema(self):
        torch.manual_seed(44)
        bits = torch.rand(2, 4, 64) < .5
        bits[0, 0] = False
        bits[0, 1] = True
        low, high = pc.possible(bits)
        self.assertEqual(len(np.unique(pc.PATHS, axis=0)), 576)
        outcomes = []
        for a, b in product(pc.PERM, repeat=2):
            z = bits.unflatten(-1, (4, 4, 4))
            outcomes.append(z[..., range(4), a, b[a]].sum(-1) > 2)
        self.assertTrue(torch.equal(low, torch.stack(outcomes).all(0)))
        self.assertTrue(torch.equal(high, torch.stack(outcomes).any(0)))
        lo, hi = pc.possible(bits[:, :1]*False)
        self.assertFalse(lo.any() or hi.any())

    def test_fit_and_bounds(self):
        coef, avg, info = pc.train(self.nodes, self.nodes[:, :, 1], np.arange(20)//4)
        self.assertLess(info['trace'][-1][0], info['trace'][0][0])
        bits = (torch.arange(64) < 32).expand(3, 20, 64)
        for _, t in pc.matrices(pc.design(self.nodes), coef, avg):
            prob, count = pc.hit_mass(bits, t)
            self.assertTrue((prob == .5).all())
            self.assertGreaterEqual(count, 0)

    def test_distinct_dependence(self):
        # Only equal-rank paths hit. Identical one-time marginals, opposite alarms.
        bits = torch.eye(4, dtype=torch.bool)[:, :, None].expand(4, 4, 4).reshape(1, 1, 64)
        rank = torch.eye(4, dtype=torch.double).expand(1, 2, 4, 4)
        self.assertEqual(pc.hit_mass(bits, rank)[0].item(), 1.)
        self.assertEqual(pc.hit_mass(bits, torch.full_like(rank, .25))[0].item(), .25)
