import unittest
import numpy as np

from experiments.E4_67C12_diagnosis.ranks import COUNT, mixtures, order, partition, current_table


class RankTest(unittest.TestCase):
    def test_rank_and_seats(self):
        support = np.zeros(COUNT, bool)
        support[[0, 4, 25]] = True
        q = -np.tile(np.arange(COUNT), (2, 1))
        q[1, 25] = 1
        q[1, 0] = -80
        q[1, 4] = -90
        plan, k = mixtures(order(q), support)
        np.testing.assert_array_equal(k[:, 0], [2, 1])
        self.assertEqual(plan[1, 0, 0], 0)
        self.assertEqual(plan[2, 0, 0], 25)
        self.assertEqual(plan[2, 0, 4], 0)
        q[0] += 10000
        np.testing.assert_array_equal(mixtures(order(q), support)[0], plan)

    def test_effects(self):
        terms = partition(np.array([[3, 1, 3, 1], [5, 5, 2, 2], [0, 2, 2, 0]], dtype=float))
        np.testing.assert_array_equal(terms['count_only'], [1, 0, 0])
        np.testing.assert_array_equal(terms['rank_only'], [0, 1, 0])
        np.testing.assert_array_equal(terms['both'], [0, 0, 1])
        self.assertTrue(terms['count_flip'][2])

    def test_same_marginal(self):
        a, b = (set(), {1}), (set(), set())
        prev = np.array([[0, 0, 1, 0], [0, 0, 0, 1]])
        _, result = current_table([a, b], [[0, 1], [1, 0]], np.array([True, True]), prev)
        self.assertEqual(result['double']['present'], [[0, 1], [1, 0]])
