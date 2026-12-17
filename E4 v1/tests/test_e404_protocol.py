import unittest

import numpy as np

from experiments.E4_04_range.protocol import GRID, ANCHOR, view


class RangeProtocolTests(unittest.TestCase):
    def test_position_and_sign(self):
        self.assertEqual(GRID, tuple(range(42, 67, 4)))
        self.assertEqual(ANCHOR, 92)
        for distance in (*GRID, ANCHOR):
            for side, sign in [('left', -1), ('right', 1)]:
                poses = np.linalg.inv(view(side, distance))
                self.assertEqual(poses.shape, (1, 4, 4, 4))
                np.testing.assert_allclose(poses[0, :, 0, 3], sign*distance*np.arange(1, 5)/1000)
                poses[0, :, 0, 3] = 0
                np.testing.assert_array_equal(poses, np.tile(np.eye(4), (1, 4, 1, 1)))

    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            view('left', 0)
        with self.assertRaises(KeyError):
            view('straight', 42)
