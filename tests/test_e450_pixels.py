"""Small deterministic checks for the independent pixel replay only."""
import unittest

import numpy as np

from scripts.check_e450_pixels import local, symmetric_window


class SourceCheck(unittest.TestCase):
    def test_local_projection_uses_difference_pixels_and_correct_class(self):
        a = np.zeros((3, 2, 1, 3), np.uint8)
        b = a.copy()
        b[:, 0] = 255
        x = np.full(a.shape, .75, np.float32)
        x[:, 1] = 1.
        self.assertEqual(local(x, a, b, True), (3, .0625, .5, .0625))
        self.assertEqual(local(x, a, b, False), (3, .5625, .5, .0625))
        self.assertEqual(local(x, b, a, True), (3, .5625, -.5, .0625))
        b[1] = a[1]
        with self.assertRaisesRegex(ValueError, "no separation"):
            local(x, a, b, True)

    def test_symmetric_window_preserves_the_peak(self):
        raw = np.array([.25, .125, 1.], dtype=np.float32)
        out = symmetric_window(raw)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, [.625, .125, .625])
