import unittest
import numpy as np

from experiments.E4_10_temporal.protocol import combine, CUT


class TestTemporal(unittest.TestCase):
    def test_sources_and_shape(self):
        a = np.arange(2*6240).reshape(2, 1, 6240, 1)
        b = -a
        out = combine(np.empty_like(a), a, b)
        np.testing.assert_array_equal(out[:, :, :CUT], a[:, :, :CUT])
        np.testing.assert_array_equal(out[:, :, CUT:], b[:, :, CUT:])
        np.testing.assert_array_equal(combine(np.empty_like(a), b, b), b)
        self.assertFalse(np.shares_memory(out, a))
        with self.assertRaises(ValueError):
            combine(out, a, b[:, :, :-1])

    def test_temporal_dim(self):
        a = np.ones((1, 32, 4, 2, 2))
        b = np.zeros_like(a)
        z = combine(np.empty_like(b), a, b, (slice(0, 3), slice(3, 4)))
        self.assertTrue(np.all(z[:, :, :3] == 1))
        self.assertTrue(np.all(z[:, :, 3] == 0))
