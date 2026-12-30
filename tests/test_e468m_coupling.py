from itertools import permutations
import unittest

import numpy as np

from experiments.E4_68M_relations.coupling import bounds


class Coupling(unittest.TestCase):
    def check_permutations(self, bits):
        k = bits.shape[1]
        orders = np.fromiter(permutations(range(k)), dtype=(np.int8, (k,)))
        lower, upper = bounds(bits)
        for result in lower, upper:
            self.assertEqual(result.shape, (len(bits),))
            self.assertEqual(result.dtype, np.int64)
        for graph, lo, hi in zip(bits, lower, upper):
            hits = graph[np.arange(k), orders].sum(axis=1)
            self.assertEqual((lo, hi), (hits.min(), hits.max()))

    def test_all_small_graphs(self):
        for k in range(1, 4):
            mask = np.arange(1 << (k * k))[:, None]
            bits = ((mask >> np.arange(k * k)) & 1).astype(bool)
            self.check_permutations(bits.reshape(-1, k, k))

    def test_all_permutations_including_nine_slots(self):
        rng = np.random.default_rng(6814)
        for k in range(4, 10):
            graph = rng.random((3, k, k)) < np.array([.1, .5, .9])[:, None, None]
            self.check_permutations(graph[:, :, ::-1])

    def test_batch_boundaries_and_shared_coupling_limit(self):
        bits = np.zeros((4099, 9, 9), dtype=bool)
        bits[1, :, :4] = True
        bits[2, :5, :] = True
        bits[4095] = np.eye(9, dtype=bool)
        bits[4096] = ~bits[4095]
        bits[4097, :7, :6] = True
        bits[4098] = True
        lo, hi = bounds(bits)
        np.testing.assert_array_equal(lo[:3], [0, 4, 5])
        np.testing.assert_array_equal(hi[:3], [0, 4, 5])
        # A shared permutation on the complementary graphs always totals 9,
        # although optimizing the two independently gives 9 hits on each.
        np.testing.assert_array_equal(lo[-4:], [0, 0, 4, 9])
        np.testing.assert_array_equal(hi[-4:], [9, 9, 6, 9])

    def test_empty_and_invalid_inputs(self):
        for result in bounds(np.empty((0, 9, 9), dtype=bool)):
            self.assertEqual(result.shape, (0,))
            self.assertEqual(result.dtype, np.int64)
        for shape in ((2, 2), (1, 2, 3), (1, 0, 0), (1, 10, 10)):
            with self.assertRaises(ValueError):
                bounds(np.empty(shape, dtype=bool))
        with self.assertRaises(TypeError):
            bounds(np.ones((1, 2, 2), dtype=np.int8))
