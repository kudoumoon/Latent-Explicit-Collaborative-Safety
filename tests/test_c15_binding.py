import unittest
import numpy as np

from experiments.E4_67C15_sources import binding as b


class BindingTest(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(1527)
        self.r = gen.normal(size=(3, 5, 144, 4))
        self.f = gen.normal(size=(3, 144, 9))
        self.w = gen.normal(size=(4, 9))

    def test_segments_ignore_capped_distance(self):
        x = dict(xyz=np.array([[[2., 0., 0.]]]), valid=np.ones((1, 1), bool),
                 time=np.ones((1, 1)), score=np.zeros((1, 1)),
                 actions=np.array([[[.8, 0., 0.]]]))
        near = b.closeness(x, 0, np.zeros((1, 11)))
        np.testing.assert_allclose(near[0, 0], 1./(1.+np.array([9., 8., 7., 6.])**2))

    def test_decomposition(self):
        u, c = b.separate(self.r, self.f)
        self.assertTrue(np.allclose(u+c, b.outer(self.r, self.f)))
        rho, q, parts = b.attribute(self.r, self.f, self.w)
        offsets = list(b.rotations(rho, q))
        self.assertTrue(np.allclose(c@self.w.ravel(), parts.sum(-1)))
        self.assertTrue(np.allclose(parts.sum(-1)+sum(offsets), 0.))
        self.assertTrue(np.allclose(0., b.separate(self.r, np.ones_like(self.f))[1]))

    def test_rotating_complete_records(self):
        order = np.roll(np.arange(144).reshape(12, 12), 3, 1).ravel()
        u, c = b.separate(self.r, self.f)
        v, j = b.separate(self.r[:, :, order], self.f[:, order])
        self.assertTrue(np.allclose(u, v) and np.allclose(c, j))
        v, j = b.separate(self.r, self.f[:, order])
        self.assertTrue(np.allclose(u, v) and not np.allclose(c, j))
        rho, q, _ = b.attribute(self.r, self.f, self.w)
        self.assertTrue(np.allclose(j@self.w.ravel(), list(b.rotations(rho, q))[2]))

    def test_swap_one_pair(self):
        r, f, w = self.r, self.f, self.w
        rho, q, _ = b.attribute(r, f, w)
        i, j = 3, 8
        delta = np.sum((rho[:, :, i]-rho[:, :, j])*(q[:, None, i]-q[:, None, j]), -1)/144.
        altered = f.copy()
        altered[:, [i, j]] = altered[:, [j, i]]
        self.assertTrue(np.allclose(delta, (b.outer(r, f)-b.outer(r, altered))@w.ravel()))
