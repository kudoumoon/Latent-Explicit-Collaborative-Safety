import unittest
import numpy as np
from experiments.E4_67C16_value import scope


class ScopeTest(unittest.TestCase):
    def test_frame(self):
        images = np.zeros((2, 480, 832, 3), np.uint8)
        images[0, 64:96, :32] = 255
        v = scope.delta(images)
        self.assertEqual(scope.peak(v, np.arange(390)), (52, 1, 765.))
        np.testing.assert_array_equal(v, scope.delta(images[::-1]))

    def test_local_no_geometry_priority(self):
        scores = np.zeros(390)
        scores[[99, 167]] = 2.
        self.assertEqual(scope.peak(scores, [167, 99, 97]), (99, 2, 2.))
        self.assertEqual(scope.peak(scores, [98, 3, 1]), (1, 3, 0.))

    def test_zero_is_not_an_anchor(self):
        scores = np.zeros(390)
        self.assertEqual(scope.peak(scores, np.arange(390)), (0, 390, 0.))
