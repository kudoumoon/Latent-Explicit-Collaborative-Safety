import itertools
import unittest

import numpy as np

from experiments.E4_67C22_segment.projection import obligations


class Projection(unittest.TestCase):
    def test_all_subsets(self):
        pair = np.arange(6)
        links = abs(pair[:, None] - pair[None, :]) <= 1

        def connect(x, y):
            return links[x].any(0) & y

        p = pair < 5
        q = pair >= 1
        for selection in itertools.product((False, True), repeat=5):
            free = np.array([*selection, False])
            need, image = obligations(p, q, free, connect)
            for subset in itertools.product((False, True), repeat=5):
                retained = free & np.array([*subset, False])
                equivalent = np.array_equal(image, connect(p & ~retained, q))
                self.assertEqual(equivalent, not (need & ~retained).any())

    def test_common_successor(self):
        # Source zero is still possible. Both sources have the same successor.
        p = np.array([True, True, False])
        q = ~p
        only_one = np.array([False, True, False])
        connect = lambda x, y: x.any() & y
        self.assertFalse(obligations(p, q, only_one, connect)[0].any())
        np.testing.assert_equal(obligations(p, q, p, connect)[0], p)
