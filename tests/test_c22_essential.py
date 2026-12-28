import itertools
import unittest

import numpy as np

from experiments.E4_67C22_segment import essential as a


class Essential(unittest.TestCase):
    def test_all_sources_required(self):
        grid = np.array([[0., 0.], [1., 0.], [2., 0.], [4., 0.]])
        last = np.array([False, True, False, False])
        targets = a.d.c.reachable(grid, last, ~last, .9, .05)
        np.testing.assert_equal(targets, [True, False, True, False])
        self.assertEqual(len(a.minimum(np.eye(4, dtype=bool)[:, targets])), 2)
        self.assertEqual(len(a.minimum(np.zeros((2, 0), bool))), 0)

    def test_joint_precedes_arbitrary_minimal_stop(self):
        bits = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], bool)
        mask = np.arange(4) == 0
        keep, stop, full = a.agenda(bits, mask, ~mask, 2)
        np.testing.assert_equal(keep, [1, 2])
        self.assertEqual((stop, full), (1, 2))
        np.testing.assert_equal(a.extend(keep, np.array([1, 0, 2])), [1, 2, 0])
        bits[:, 0] = False
        self.assertEqual(a.agenda(bits, mask, ~mask, 2)[1:], (-1, -1))
        with self.assertRaises(ValueError):
            a.minimum(bits)

    def test_small_exact(self):
        rng = np.random.default_rng(671)
        for _ in range(12):
            bits = rng.random((6, 8)) < .35
            bits = bits[:, bits.any(0)]
            exact = min(sum(row) for row in itertools.product([False, True], repeat=6)
                        if bits[list(row)].any(0).all())
            self.assertEqual(len(a.minimum(np.tile(bits, (1, 2)))), exact)
