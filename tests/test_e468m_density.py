import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import density as d, rigid_field as rf


class DistributionTests(unittest.TestCase):
    def test_target_ties_and_visibility(self):
        diff = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [2., 0., 0.]]])
        valid = torch.tensor([[False, True, True, True]])
        q = d.nearest(diff, torch.zeros(1, 3), valid)
        self.assertEqual(q.tolist(), [[0., .5, .5, 0.]])
        with self.assertRaisesRegex(ValueError, 'no valid'):
            d.nearest(diff, torch.zeros(1, 3), valid & False)

    def test_fit_and_replay(self):
        x = torch.tensor([[[0.], [1.], [1000.]], [[0.], [-1.], [-1000.]]])
        target = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
        valid = torch.tensor([[True, True, False]]).expand(2, -1)
        a, loss = d.fit(x, valid, target, torch.ones(2))
        b, _ = d.fit(x, valid, target, torch.ones(2))
        self.assertTrue(torch.equal(a, b))
        self.assertLess(loss[-1][0], loss[0][0])
        self.assertGreater(a.item(), 0.)

    def setUp(self):
        torch.manual_seed(47)
        b, s, k = 3, 7, rf.me.align.K
        g = torch.randn(b, 3, s, k, 8)
        v = torch.randn(b, 2, s, k, 3)
        self.obs = rf.Edges(g, v, v.roll(1, 2), torch.rand(b, 3, s, k) > .1,
                            torch.randn(b, 3, s, k, 3))
        self.obs.visibility[1, 1, 0] = False
        self.ids = np.array([1, 0])
        self.source = torch.randn(b, s)
        self.xyz = torch.randn(b, s, 3)

    def test_vote_and_match_isolation(self):
        obs, ids, s, x = self.obs, self.ids, self.source, self.xyz
        mask, truth = s[ids] < 20, torch.randn(2, 3, 7, 3)
        p, _ = d.conditional_match(obs, ids, 'hy', (mask, truth))
        w, _ = d.conditional_trust(obs, ids, 'hy', mask, s, x)
        model = d.Density('hy', p, w)
        a, b = model.weights(obs, s, x, ids)
        self.assertEqual(a[0, 1, 0].abs().sum(), 0.)
        self.assertEqual(b[0, 1, 0], 0.)
        torch.testing.assert_close(b.sum(-1), torch.ones_like(b[..., 0]))
        obs.hy[0].mul_(10.)
        obs.hy[2].fill_(float('nan'))
        c, e = model.weights(obs, s, x, ids)
        for old, new in [(a, c), (b, e)]:
            torch.testing.assert_close(old[0], new[0])
            torch.testing.assert_close(old[:, 2], new[:, 2])

    def test_exact_prior(self):
        obs, ids, s, x = self.obs, self.ids, self.source, self.xyz
        for arm in rf.ARMS:
            prior = rf.RigidField(arm)
            old = prior(obs, s, x, ids)
            point, vote = d.prior_weights(prior, obs, s, ids)
            new = rf.solve(x[ids], point, vote, obs.visibility[ids].any(-1))
            for original, replay in zip(old, new, strict=True):
                self.assertTrue(torch.equal(original, replay))
