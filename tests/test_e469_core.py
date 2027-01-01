import unittest

import numpy as np

from experiments.E4_69_system.core import identify, model_motion, resolve


class TestCoreMapping(unittest.TestCase):
    def setUp(self):
        self.bank = np.zeros((41, 25, 2))
        self.bank[:, -1, 0] = np.arange(41)

    def test_orders(self):
        for order in [[40, 6], [6, 40]]:
            self.assertEqual(resolve(self.bank, [0, 0], [[i, 0] for i in order]),
                             (0, tuple(order)))

    def test_unmatched_endpoint(self):
        with self.assertRaises(ValueError):
            identify(self.bank, [1.01, 0])

    def test_duplicate_endpoint_and_score(self):
        with self.assertRaises(ValueError):
            resolve(self.bank, [0, 0], [[1, 0], [1, 0]])
        self.bank[10, -1] = self.bank[0, -1]
        with self.assertRaises(ValueError):
            identify(self.bank, [0, 0])

    def test_request_is_not_a_view(self):
        path = model_motion(self.bank, 6)
        self.assertFalse(np.shares_memory(path, self.bank))
        self.assertFalse(path.flags.writeable)
        with self.assertRaises(ValueError):
            model_motion(self.bank, -1)
