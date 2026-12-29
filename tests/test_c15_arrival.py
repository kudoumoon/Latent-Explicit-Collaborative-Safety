import unittest
import numpy as np

from experiments.E4_67C15_sources import arrival


class ArrivalTest(unittest.TestCase):
    def test_raw_absence_is_not_conditioned(self):
        a = np.array(['STOP', 'BLOCK', 'FREE', 'BLOCK'])
        b = np.array(['stop', 'BLOCK', 'FREE', 'BLOCK'])
        has = np.array([False, True, False, False])
        np.testing.assert_array_equal(arrival.align_scope(a, b, ~has, has),
                                      [False, False, False, True])

    def test_partition(self):
        n = np.arange(8)
        a = np.ones(8, bool)
        old, current, moving = [n & i > 0 for i in (1, 2, 4)]
        m = arrival.group_masks(a, a, old, current, moving, a, a)
        for i in range(8):
            np.testing.assert_array_equal(m[f'missing_{i:03b}'], n == i)
        self.assertEqual(m['no_support_tested'].sum(), 1)
        self.assertEqual(m['no_support_untested'].sum(), 0)
        self.assertEqual(m['free_without_old'].sum(), 2)
