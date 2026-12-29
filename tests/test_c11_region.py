import unittest
import numpy as np
from experiments.E4_67C11_value.region import order, region
from experiments.E4_67C11_value.region_score import properties


class RegionTest(unittest.TestCase):
    def test_region_never_exact(self):
        p = np.arange(4800)
        row, col, ids = region(np.full_like(p, 47), p)
        self.assertFalse((row % 12 == 6).any())
        self.assertTrue((ids//1560 == 11).all())
        self.assertEqual(col.max(), 588)
        with self.assertRaises(ValueError):
            region(np.array([48]), np.array([2]))

    def test_collision_bound(self):
        r = properties(np.array([0, 1, 3]), np.array([0, 0, 1]), np.array([0, 0, 2]),
                       np.array([False, True, False]))
        self.assertEqual(r, (1, 0))

    def test_signed_colour_and_no_stop(self):
        rgb = np.zeros((49, 360, 624, 3), np.uint8)
        rgb[-1, 1, 1] = 255
        rgb[2, 3, 42] = 100
        m, pool, _, _ = order(np.array([1, 2, 3]), np.array([0, 1, 2]), np.array([[1, 1], [2, 2], [3, 3]]),
                               np.ones(3, bool), np.array([[1, 1, 0], [0, 0, 1]], bool),
                               np.array([True, False]), rgb, {})
        self.assertEqual(m['pixel_change'], 0)
        self.assertEqual(m['recent'], 1)
        np.testing.assert_array_equal(pool, [0, 1])
