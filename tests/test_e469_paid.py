import unittest

import numpy as np

from experiments.E4_69_system import paid


class TestPaid(unittest.TestCase):
    def test_capacity(self):
        x, y, known, use = paid.offsets()
        self.assertFalse((known & use).any())
        self.assertEqual(int(known.sum()), 4800)
        self.assertTrue((use.sum(1) == 139).all())
        self.assertFalse(((x % 12 == 6) & (y % 12 == 6)).any())

    def test_promotion(self):
        self.assertEqual(paid.slate([3, 1, -1, -1], [0, 1, 2, 3]), [3, 1, 0, 2])
        self.assertEqual(paid.top(np.ones(9)).tolist(), [0, 1, 2, 3])

    def test_sparse_filter(self):
        mask = np.zeros((1560, 144), bool)
        mask[53, 1] = True
        keep, p = paid.mask_points(np.array([[48, 13, 12], [47, 13, 12], [42, 14, 12]]), mask)
        self.assertEqual(keep.tolist(), [True, False, False])
        self.assertEqual(p.tolist(), [53]*3)
