import unittest

import numpy as np

from experiments.E4_68H5_update import observe


class Observation(unittest.TestCase):
    def test_access(self):
        queries = []
        bank = np.zeros((3, 1560))
        ids = np.array([2, 4, 12, 20])

        def buy(i):
            queries.append(i)
            return np.zeros((3, 12, 12))

        flow, _ = observe.sample(buy, ids, bank, np.eye(3), np.eye(3))
        np.testing.assert_array_equal(queries, ids)
        self.assertFalse(flow.any())
        bank[:, 4] = 1
        with self.assertRaises(ValueError):
            observe.sample(buy, ids, bank, np.eye(3), np.eye(3))
