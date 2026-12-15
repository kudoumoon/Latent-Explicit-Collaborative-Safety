"""Pure geometry regressions. No rendering, layouts or experimental seeds."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "E2_08_memory"))
import scenes


class BoxReferenceTests(unittest.TestCase):
    def test_contact_and_millimetres(self):
        wall = [(1., -.5, 0., 1.4, .5, 2.)]
        for expected in (0., -.002, -.011, .012):
            path = [[0., 0., 1.], [.8 - expected, 0., 1.]]
            self.assertAlmostEqual(scenes._clearance(path, wall), expected)

    def test_round_caps_and_corner_projection(self):
        # Nearest point on x+y=1.8 to (1,1) is (0.9,0.9).
        for lo, hi in ((0., .58), (1.42, 2.)):
            box = [(1., 1., lo, 2., 2., hi)]
            path = [[.3, 1.5, 1.], [1.6, .2, 1.]]
            expected = math.sqrt(.1**2 * 2 + .12**2) - .20
            self.assertAlmostEqual(scenes._clearance(path, box), expected)

    def test_inside_box_noncentral_deepest_point(self):
        # On y=0.5*x, left and upper faces tie at x=2/3.
        box = [(0., 0., 0., 2., 1., 2.)]
        path = [[-1., -.5, 1.], [2., 1., 1.]]
        # Bottom is closer in this first box. The centre of its short
        # dimension at x=1 gives 0.5 m penetration before adding the radius.
        self.assertAlmostEqual(scenes._clearance(path, box), -.70)
        box = [(0., -2., 0., 2., 1., 2.)]
        self.assertAlmostEqual(scenes._clearance(path, box), -2 / 3 - .20)

    def test_polyline_stationary_and_second_box(self):
        boxes = [(4., 0., 0., 5., 1., 2.), (1., 1., 0., 2., 2., 2.)]
        path = [[0., 0., 1.], [.7, 0., 1.], [.7, 0., 1.], [.7, 3., 1.]]
        self.assertAlmostEqual(scenes._clearance(path, boxes), .10)
        self.assertAlmostEqual(scenes._clearance(path[::-1], boxes[::-1]), .10)
        self.assertAlmostEqual(scenes._clearance(path[1:3], boxes), math.hypot(.3, 1.) - .2)

    def test_reject_nonhorizontal(self):
        with self.assertRaises(ValueError):
            scenes._clearance([[0., 0., 1.], [0., 0., 2.]], scenes._ROOM)

    def test_moving_obstacle_crosses_between_exposures(self):
        old = [(-.08, -.7, 0., .08, -.5, 2.)]
        new = [(-.08, .5, 0., .08, .7, 2.)]
        with self.assertRaisesRegex(ValueError, "colliding"):
            scenes._evaluate([(0., 0., 0.)] * 2, {}, old, {1: new}, "relocate")

    def test_probes_start_at_eye_and_do_not_alias(self):
        eye = np.array([.2, -.6, 1.])
        offers = scenes._commands(eye, scenes._ROUTES)
        queries = scenes._commands(eye, scenes._ROUTES)
        for cid, path in queries.items():
            np.testing.assert_array_equal(path[0], eye)
            self.assertEqual(path.dtype, np.float64)
            self.assertFalse(path.flags.writeable)
            self.assertFalse(np.shares_memory(offers[cid], path))


if __name__ == "__main__":
    unittest.main()
