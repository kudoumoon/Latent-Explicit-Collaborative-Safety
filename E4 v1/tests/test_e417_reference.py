"""Synthetic checks for the independent upright sweep. No engine data."""
import json
import unittest

import numpy as np

from experiments.E4_17_trajectory import reference


def clearance(p, lo, hi):
    # Independent scalar distance between three interval pairs: a moving
    # vertical line segment and a fixed occupied cube.
    x, y, z = p
    return np.sqrt(max(0., lo[0]-x, x-hi[0])**2 +
                   max(0., lo[1]-y, y-hi[1])**2 +
                   max(0., lo[2]-z-.30, z-.30-hi[2])**2) - .20


def convex_minimum(a, b, lo, hi):
    """Ternary search uses convexity only, with no face-plane partitions."""
    left, right = 0., 1.
    for _ in range(90):
        u, v = (2*left+right)/3, (left+2*right)/3
        if clearance(a+u*(b-a), lo, hi) <= clearance(a+v*(b-a), lo, hi):
            right = v
        else:
            left = u
    return clearance(a+(left+right)*.5*(b-a), lo, hi)


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((60, 60, 60), dtype=bool)
        self.grid[30, 30, 30] = True

    def at(self, points):
        return reference.evaluate(self.grid, [0., 0., 0.], .05, np.array(points)*[1., -1., 1.])

    def test_contact_and_tolerance(self):
        for delta, state in ((-.002, 'PENETRATION'), (-.001, 'CONTACT'), (0., 'CONTACT'),
                             (.001, 'CONTACT'), (.002, 'FREE'), (.05, 'FREE')):
            for point in ([1.30-delta, 1.52, 1.52], [1.52, 1.52, 2.05+delta]):
                result = self.at([point, point, point])
                self.assertEqual(result['state'], state)
                self.assertAlmostEqual(result['gap_m'], delta, places=12)
                self.assertEqual(result['checked'], 1)
                self.assertEqual(result['witness_voxel'], [30, 30, 30])
                json.dumps(result, allow_nan=False)

    def test_domain_and_censoring(self):
        for outside in ([.2, .2, .4999], [1., 1., 2.5001], [2.8001, 1., 1.], [1., .199, 1.]):
            result = self.at([[1.5, 1.5, 1.5], outside])
            self.assertFalse(result['inside'])
            self.assertEqual(result['state'], 'UNKNOWN')
            self.assertIsNone(result['gap_m'])
            self.assertIsNone(result['gap_lower_m'])
        for point in ([.2, .2, .5], [2.8, 2.8, 2.5], [1.249, 1.51, 1.52]):
            result = self.at([point])
            self.assertTrue(result['inside'])
            self.assertEqual(result['state'], 'FREE')
            self.assertTrue(result['truncated'])
            self.assertIsNone(result['gap_m'])
            self.assertEqual(result['gap_lower_m'], .05)
        self.grid[:] = False
        self.assertEqual(self.at([[1., 1., 1.]])['checked'], 0)

    def test_world_y_reflection_and_local_tiles(self):
        grid = np.zeros((135, 150, 130), dtype=bool)
        grid[65, 81, 70] = True
        origin = np.array([-2., -5., -2.])
        path = [[-1., 3.2, -.5], [3.55, -1.35, 3.5]]
        # At t=.5 the path crosses (1.275, .925, 1.5), the occupied box.
        result = reference.evaluate(grid, origin, .05, path)
        self.assertLess(result['examined'], grid.size)
        self.assertEqual(result['checked'], 1)
        self.assertEqual(result['state'], 'PENETRATION')
        self.assertEqual(result['gap_m'], -.2)
        self.assertEqual(result['witness_voxel'], [65, 81, 70])
        self.assertTrue(reference.evaluate(grid, origin, .05, [[1.275, -.925, 1.5]])['truncated'])

    def test_dense_corner_and_slope(self):
        lo, hi = np.full(3, 1.50), np.full(3, 1.55)
        path = np.array([[1., 1.72, 2.], [1., 1.72, 2.],
                         [1.72, 1., 1.76], [2., 1.4, .65]])
        exact = self.at(path)['gap_m']
        self.assertIsNotNone(exact)
        dense = min(clearance(a+t*(b-a), lo, hi) for a, b in zip(path, path[1:])
                    for t in np.linspace(0., 1., 10001))
        bound = np.linalg.norm(np.diff(path, axis=0), axis=1).max()/20000
        self.assertGreaterEqual(dense, exact-1e-12)
        self.assertLessEqual(dense, exact+bound+1e-12)
        self.assertAlmostEqual(self.at(path[::-1])['gap_m'], exact)

    def test_random_polyline_vs_convex_search(self):
        rng = np.random.default_rng(786)
        self.grid[27, 34, 24] = self.grid[36, 29, 36] = True
        boxes = [(i*.05, (i+1)*.05) for i in np.argwhere(self.grid)]
        for _ in range(48):
            path = rng.uniform(.55, 2.45, (4, 3))
            expected = min(convex_minimum(a, b, lo, hi) for a, b in zip(path, path[1:])
                           for lo, hi in boxes)
            actual = self.at(path)
            if expected > .05:
                self.assertTrue(actual['truncated'])
            else:
                self.assertAlmostEqual(actual['gap_m'], expected, places=11)
            self.assertLessEqual(actual['checked'], 3)

    def test_reject_invalid_input(self):
        for grid, origin, scale, path in (
                (self.grid.astype(int), np.zeros(3), .05, [[1., 1., 1.]]),
                (self.grid, [0., 0.], .05, [[1., 1., 1.]]),
                (self.grid, np.zeros(3), 0., [[1., 1., 1.]]),
                (self.grid, np.zeros(3), .05, []),
                (self.grid, np.zeros(3), .05, [[1., np.nan, 1.]])):
            with self.assertRaises(ValueError):
                reference.evaluate(grid, origin, scale, path)
