import unittest

import numpy as np
from scipy.special import softmax
from scipy.optimize import approx_fprime
import torch

from experiments.E4_68M_relations import factor_fit as f


class TestFactor(unittest.TestCase):
    def test_first_block_unchanged(self):
        x = np.random.default_rng(71).normal(size=(8, 7))
        x[:, 0] = 0.
        for order, a, b in [('fixed', [1, 2, 3], [4, 5, 6]),
                            ('active', [4, 5, 6], [1, 2, 3])]:
            p = f.combined(x, order)
            prior = softmax(x[:, [0]+a], axis=-1)
            conditional = softmax(x[:, [0]+b], axis=-1)
            np.testing.assert_allclose(p[:, a], prior[:, 1:])
            np.testing.assert_allclose(p[:, [0]+b], prior[:, :1]*conditional)
            other = x.copy()
            other[:, b] += 4
            np.testing.assert_allclose(f.combined(other, order)[:, a], p[:, a])

    def test_gradient(self):
        rng = np.random.default_rng(2)
        x = torch.tensor(rng.normal(size=(24, 4)))
        params = rng.normal(size=14)
        valid = torch.tensor(np.eye(7, dtype=bool)[np.arange(8) % 7])
        valid[2, 1] = True
        keep = torch.tensor(f.routing(4, 2, 1))
        self.assertEqual(keep[-4:].tolist(), [0, 1, 0, 1])
        for order in f.ORDERS:
            def fun(q):
                return f.objective(q, x, valid, order, keep)
            gradient = approx_fprime(params, lambda q: fun(q)[0], 1.e-7)
            np.testing.assert_allclose(gradient, fun(params)[1], atol=1.e-5)
        p, info = f.estimate(x, valid.numpy(), 'fixed', 2, 1)
        self.assertTrue(info['success'])
        self.assertTrue((p[keep.numpy() == 0] == 0.).all())

    def test_route_identity(self):
        # A factorization gives zero NLL difference of differences at equal branch scores.
        rng = np.random.default_rng(22)
        x = rng.normal(size=(3, 3))
        y = rng.normal(size=(3, 3))
        for order in ('active', 'fixed'):
            def nll(a, b):
                return -np.log(f.combined(np.c_[np.zeros(3), a, b], order))
            np.testing.assert_allclose(nll(x, x)+nll(y, y), nll(x, y)+nll(y, x))
