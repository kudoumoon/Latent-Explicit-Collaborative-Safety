"""Local causes do not compete for normalized probability mass."""
import unittest

import torch
import numpy as np

from experiments.E4_68H_relations import events as e
from experiments.E4_68H_relations import ledger as m


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.shape = (3, 34, 4, 2)
        self.center = torch.zeros((*self.shape, 3), dtype=torch.bool)
        self.center[0, 0, 0, 0, :2] = True
        self.center[0, 0, 1, 0, 0] = True
        self.book = {k: torch.zeros(self.shape, dtype=torch.bool) for k in m.FIELDS}
        self.book['drop'] = torch.zeros((*self.shape, 2), dtype=torch.bool)
        self.buy = torch.zeros((3, 1, 4, 1), dtype=torch.bool)
        self.buy[0, 0, 0, 0] = True
        self.score = -torch.ones((*self.shape, 6))
        self.score[0, 0, 0, 0, 1:3] = torch.tensor([3., 2.])
        self.score[0, 0, 1, 0, 1] = 1.

    def test_revocation_scope(self):
        before = m.support(self.center, self.book, self.buy)
        self.book['refute'][0, 0, 0, 0] = True
        self.book['drop'][0, 0, 0, 0, 0] = True
        updated = m.support(self.center, self.book, self.buy)
        self.assertEqual((updated != before).sum().item(), 1)
        self.assertEqual(m.reduce(self.score, before)[0, 0].item(), 3.)
        self.assertEqual(m.reduce(self.score, updated)[0, 0].item(), 2.)
        broad = m.support(self.center, self.book, self.buy, 'blanket')
        self.assertEqual(m.reduce(self.score, broad)[0, 0].item(), 1.)
        self.book['hit'][0, 0, 0, 0] = True
        self.score[0, 0, 0, 0, 4] = 4.
        renewed = m.support(self.center, self.book, self.buy)
        self.assertEqual(m.reduce(self.score, renewed)[0, 0].item(), 4.)

    def test_non_observation(self):
        before = m.support(self.center, self.book, ~self.buy)
        self.book['unknown'].fill_(True)
        self.book['hit'][:, :, 1] = True
        self.book['drop'][:, :, 3] = True
        self.assertTrue(torch.equal(before, m.support(self.center, self.book, self.buy)))

    def test_public_centers(self):
        a = np.zeros((1, 34, 3))
        a[0, 0, 0] = a[0, 1, 2] = 1.
        z = np.ones((1, 49, 30, 52))
        z[:, 36, 0, 0] = 0.
        k = np.array([[[50., 0., 6.], [0., 50., 6.], [0., 0., 1.]]])
        x, c = m.public_geometry(dict(z=z, k=k, action=a), np.arange(4)[None])
        self.assertEqual(x.shape, (1, 34, 4, 2, 14))
        self.assertTrue(c[0, 1, 0, 1, 2] and not c[0, 1, 0, 1, 0])
        self.assertFalse(c[0, 1, 0, 0, 2])

    def test_no_global_coupling(self):
        torch.manual_seed(1)
        z = torch.randn((*self.shape, 14))
        h = torch.randn(3, 4, 32)
        d = torch.rand(self.shape)
        prior = torch.zeros(3, 34)
        x = e.represent(z, prior, h, d, 'relation')
        net = m.SourceModel(x.size(-1))
        out, _ = net(x)
        h[0, 1] += 4.
        edited, _ = net(e.represent(z, prior, h, d, 'relation'))
        self.assertTrue(torch.equal(edited[:, :, 0], out[:, :, 0]))
        self.assertFalse(torch.equal(edited[:, :, 1], out[:, :, 1]))
        proxy = torch.zeros(self.shape[:-1], dtype=torch.bool)
        loss, _ = m.objective(net, x, self.center, self.book, torch.zeros_like(prior).bool(),
                              proxy, prior > 0, True)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_independent_residual(self):
        y = torch.ones(3, 34, dtype=torch.bool)
        self.book['hit'][0, 0, 0, 0] = True
        proxy = torch.zeros(self.shape[:-1], dtype=torch.bool)
        c = torch.zeros_like(y)
        c[1, 3] = True
        t = m.targets(self.book, y, proxy, c)
        self.assertFalse(t[1, 3, ..., 3].any())
        self.assertFalse(t[0, 0, 0, :, 3].any())
        self.assertTrue(t[0, 0, 1:, :, 3].all())
        self.assertFalse(t[..., 4].any())

    def test_replay_preserves_exact_h1_folds(self):
        for fold in range(4):
            chunks, restore = e.schedule(fold)
            train, test = m.f.fold_ids(fold)
            np.testing.assert_array_equal(chunks[0], test)
            np.testing.assert_array_equal(np.concatenate(chunks[1:]), train)
            np.testing.assert_array_equal(np.concatenate(chunks)[restore], np.arange(39))
