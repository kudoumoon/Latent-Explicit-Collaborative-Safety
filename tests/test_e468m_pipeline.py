import unittest
import numpy as np
from experiments.E4_68M_relations import pipeline as p


class OwnScope(unittest.TestCase):
    def test_clocks_and_scope(self):
        parts = np.ones((3, 2, 3), bool)
        parts[2, 1, 1] = False
        flags = np.zeros((3, 3), bool)
        flags[2, :2] = True
        i, j = p.intersect(parts, flags, np.array([False, True]))
        np.testing.assert_array_equal(i, [1])
        np.testing.assert_array_equal(j, [0])
        flags[1, 0] = True
        with self.assertRaises(ValueError):
            p.intersect(parts, flags, np.array([False, True]))

    def test_no_cross_action(self):
        parts = np.zeros((3, 2, 1), bool)
        parts[2, 1, 0] = True
        i, j = p.intersect(parts, np.ones((3, 1), bool), np.array([True, False]))
        self.assertEqual(len(i)+len(j), 0)
