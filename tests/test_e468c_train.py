import unittest

import numpy as np
import torch

from experiments.E4_68C_future import train as t


class Supervision(unittest.TestCase):
    def test_orthogonal(self):
        raw = torch.randn(4, 9, 4, 2, 2, 5, dtype=torch.double)
        z = t.rotate(raw)
        torch.testing.assert_close(raw.square().sum(-3), z.square().sum(-3))
        torch.testing.assert_close(z[..., 1, :, :]*2**.5, raw[..., 1, :, :]-raw[..., 0, :, :])

    def test_no_test_cells(self):
        rng = np.random.default_rng(22)
        gap = np.sort(rng.normal(size=(8, 3, 9)), axis=1)[:, ::-1]
        train = np.arange(6)
        real, _ = t.targets(gap < -.001, gap, train, False, 12)
        alt, n = t.targets(gap < -.001, gap, train, True, 12)
        self.assertGreater(n, 0)
        np.testing.assert_array_equal(real[..., :2], alt[..., :2])
        gap[6:] = -50
        for side in (0, 1):
            np.testing.assert_array_equal(np.sort(alt[side::2, ..., 2].ravel()),
                                          np.sort(real[side::2, ..., 2].ravel()))
        np.testing.assert_array_equal(alt, t.targets(gap < -.001, gap, train, True, 12)[0])

    def test_short_request_and_auxiliary(self):
        rng = torch.Generator().manual_seed(22)
        h = torch.randn(2, 9, 4, 2, 2, 4, generator=rng, dtype=torch.double)
        g = torch.randn(2, 3, 9, 12, generator=rng, dtype=torch.double)
        p = g[..., 0] > 0
        x = (h, g, ~p, p, p.any(-1))
        tgt = g[:, :2, :, :3].sigmoid()
        for arm in t.ARMS:
            m = t.Reader(arm, 4).double()
            prior = t.b.forecast(m, h, g)
            short = t.b.forecast(m, h, g[:, :1])
            for key in short:
                torch.testing.assert_close(short[key], prior[key][:, :1])
            cost = t.loss(m, *x, tgt)
            cost.backward()
            self.assertTrue(torch.isfinite(cost))
            if arm == 'none':
                self.assertIsNone(m.future[0].weight.grad)
            if arm == 'binary':
                torch.testing.assert_close(cost, t.loss(m, *x, tgt*torch.tensor([1, 1, 0])))
            if arm == 'delta_old':
                # Same losses as split given this time basis.
                torch.testing.assert_close(cost, t.b.objective(m, *x, None))
