import unittest
import numpy as np

from experiments.E4_67C14_relations.pairing import pair, binding, closest, link


class TestPairing(unittest.TestCase):
    def test_closest_schema_includes_last_segment(self):
        x = dict(xyz=np.array([[[1., 0., 0.]]]), valid=np.ones((1, 1), bool),
                 actions=np.array([[[1., 0., 0.], [0., 0., 0.]]]),
                 score=np.ones((1, 1)), time=np.zeros((1, 1)))
        f = link.features(x, 0, 'geo', np.zeros((1, 11)))
        np.testing.assert_allclose(closest(f).ravel(), [1., 1./26])
        self.assertLess(f[0, 0, 9], f[0, 0, 10])
        f[..., 5] = 0.
        with self.assertRaises(ValueError):
            closest(f)

    def test_mean_is_null(self):
        rnd = np.random.default_rng(14)
        q = rnd.normal(size=(2, 144))
        g = rnd.uniform(size=(2, 3, 144))
        a, b = pair(q, g)
        cycled = [pair(binding.rotate(q, i), g)[0] for i in range(12)]
        np.testing.assert_allclose(np.mean(cycled, 0), b, atol=1.e-14)
        self.assertGreater(np.max(abs(a-b)), 0.)
        np.testing.assert_array_equal(binding.rotate(a, 7),
                                      pair(binding.rotate(q, 7), binding.rotate(g, 7))[0])

    def test_support_constant_in_each_slot(self):
        q = np.repeat(np.arange(12.).reshape(1, -1), 12, 1)
        g = np.arange(34*144).reshape(1, 34, 144)
        a, b = pair(q, g)
        np.testing.assert_array_equal(a, b)

    def test_movement_specific(self):
        q = np.zeros((1, 144))
        q[0, 1] = 1.
        g = np.zeros((1, 2, 144))
        g[0, 0, 1] = g[0, 1, 2] = 1.
        a, b = pair(q, g)
        np.testing.assert_array_equal(a.sum(-1), [[1., 0.]])
        np.testing.assert_array_equal(b.sum(-1), [[1./12, 1./12]])
