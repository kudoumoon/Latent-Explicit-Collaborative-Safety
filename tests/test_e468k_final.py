import unittest

import numpy as np

from experiments.E4_68K_relations.complement import partitions
from experiments.E4_68K_relations.final import policy, withdrawn


class Selection(unittest.TestCase):
    def test_no_outer_leak(self):
        for outer in range(4):
            seen = []
            for train, test in partitions(outer):
                self.assertNotIn(outer, train//3 % 4)
                self.assertFalse(np.intersect1d(train//3, test//3).size)
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(39)))

    def test_protection_is_a_policy(self):
        ref = np.array([.8, .45, .3])
        forecast = np.array([.4, .53, .21])
        floor = np.array([False, False, True])
        result = policy(forecast, ref, floor)
        np.testing.assert_array_equal(result['signed'][1], [False, True, True])
        np.testing.assert_array_equal(result['positive'][1], [True, True, True])
        np.testing.assert_array_equal(result['signed'][0], forecast)

    def test_scoped_old_point(self):
        ids = np.array([[[3122, 6242, 3123], [3122, 3123, 3124]]])
        tickets = np.array([[2, 3, 4, 5]])
        drop = np.zeros((1, 2, 4, 2, 2), bool)
        drop[0, 0, 0, 1, 0] = True
        drop[0, 1, 1, 0, 1] = True
        state = withdrawn(ids, tickets, drop)
        self.assertEqual(state.sum(), 1)
        self.assertTrue(state[0, 0, 0, 1])
