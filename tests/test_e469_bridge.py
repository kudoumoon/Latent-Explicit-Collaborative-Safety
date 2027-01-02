"""C22 routing leaves the physical controller in charge."""
import unittest
import numpy as np
from experiments.E4_69_system.bridge import select, d


class BridgeTest(unittest.TestCase):
    def test_late(self):
        cols = np.arange(64)
        np.testing.assert_array_equal(select(cols, True, .01, 44), cols)

    def test_addresses_and_budget(self):
        cols = np.arange(64)
        for p, n in [(.5,16), (.49,4)]:
            chosen = select(cols, False, p, 12)
            self.assertEqual(len(np.unique(chosen)), n)
            np.testing.assert_array_equal(chosen[:3*n//4], cols[:3*n//4])
            self.assertLess(abs(d.THETA[chosen[3*n//4]]), .06)
            np.testing.assert_array_equal(select(cols, False, p, 38), chosen)

    def test_baseline(self):
        np.testing.assert_array_equal(select(np.arange(64), False), np.arange(16))
        with self.assertRaises(ValueError):
            select(np.arange(64), False, .99, 390)
