import unittest
import numpy as np

from experiments.E4_67C4_safety.fixtures import world, frame, targets


class Changes(unittest.TestCase):
    def test_visibility_and_support(self):
        for seen in (False, True):
            w = world(34, .72, False, seen)
            _, _, d = frame(w, 4, 'static')
            self.assertEqual(len(targets(d, w.poses[4], w.axes)), 2)
            a, b, c = frame(w, 8, 'static')
            x, y, z = frame(w, 8, 'color0')
            self.assertEqual(np.array_equal(a, x), not seen)
            np.testing.assert_array_equal(b, y)
            np.testing.assert_array_equal(c, z)
