import unittest
import numpy as np

from experiments.E4_67C7B_residual.predict import close, pool_terms, split


class TestResidual(unittest.TestCase):
    def test_axes(self):
        u = np.arange(15)[:, None, None]+np.arange(26)[None, :, None]
        v = np.broadcast_to(u, (3, 15, 26, 8)).copy().astype(float)
        close(split(v)[1], 0)
        v[1, 3, 5, 3] += 1
        axis, r = split(v)
        close(axis+r, v)
        close(sum(np.roll(r, k, 2) for k in range(26)), 0.)
        self.assertGreater(r[1, 3, 5, 3], .8)

    def test_convexity(self):
        s = np.array([[0., 0., -np.inf], [2., -3., 6.]])
        d = np.array([[1., -1., 0.], [-2., -2., -2.]])
        mu, kl = pool_terms(s, d)
        close(mu, [0, -2])
        self.assertGreater(kl[0], 0)
        close(kl[1], 0)
        close(mu+kl, np.logaddexp.reduce(s+d, 1)-np.logaddexp.reduce(s, 1))

    def test_finite(self):
        with self.assertRaises(ValueError):
            split(np.full((3, 15, 26, 8), np.nan))
