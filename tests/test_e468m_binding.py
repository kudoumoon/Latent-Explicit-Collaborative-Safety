import unittest

import numpy as np

from experiments.E4_68M_relations import binding_swap as b


class Binding(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(68032)
        self.q = rng.random((2, 5, 3, 2, 8))
        self.q /= self.q.sum(-1, keepdims=True)
        self.v = rng.normal(size=self.q.shape)
        x = rng.random((2, 5, 3, 2, 8)) > .5
        x[:, :, :, 0] = np.array([True, True, True, False, False, False, False, False])
        self.masks = b.zones(*x, np.tile([0, 1, 2, 3, 3, 3, 3, 3], (5, 1)))
        self.raw = rng.normal(size=(2, 5, 7))
        self.raw[..., 0] = 0.

    def test_partition_and_identity(self):
        z = b.evaluate(self.q, self.v, self.raw, self.masks)
        delta = (self.q*self.v*b.SIGN).sum((-1, -2))
        np.testing.assert_allclose(z['allocation']+z['content'], delta[0]-delta[1])
        np.testing.assert_allclose(z['equal_union_mass'], z['equal_neither_mass'])
        self.assertFalse(self.masks['penetrating'][:, :, 1].any())

    def test_direct_exchange(self):
        z = b.evaluate(self.q, self.v, self.raw, self.masks)
        swap = np.where(self.masks['onset'], self.v[::-1], self.v)
        other = self.raw.copy()
        other[:, :, 4:] += (self.q*(swap-self.v)*b.SIGN).sum((-1, -2))
        np.testing.assert_allclose(b.gap(*other), z['onset'], atol=1.e-10)

    def test_no_support(self):
        self.q[..., 0] = 0.
        z = b.evaluate(self.q, self.v, self.raw, self.masks)
        np.testing.assert_array_equal(z['equal_separated'], z['pre'])
        self.assertEqual(b.stats(z, np.arange(5))['equal_penetrating']['support'], 0)

    def test_same_hidden(self):
        z = b.evaluate(self.q, [self.v[0]]*2, self.raw, self.masks)
        np.testing.assert_array_equal(z['pre'], z['all'])
        self.assertTrue(z['allocation'].any())
