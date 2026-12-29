"""Synthetic ray checks against direct intersections with individual boxes."""
import unittest

import numpy as np

from experiments.E4_17_trajectory.sensor import measure


def camera(eye, pitch=0.):
    # Facing UE +X. Package +Y points left. Pitch is positive upward.
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([[0., s, c, eye[0]], [-1., 0., 0., -eye[1]],
                     [0., -c, s, eye[2]], [0., 0., 0., 1.]])


K = np.array([[40., 0., 39.5], [0., 50., 29.5], [0., 0., 1.]])
AXIAL = np.array([[10., 0., 40.], [0., 10., 30.], [0., 0., 1.]])


class SensorTest(unittest.TestCase):
    def test_axial_first_hit_and_coordinates(self):
        grid = np.zeros((60, 90, 80), bool)
        grid[30] = True
        grid[20, 45:] = True
        pose = camera([.025, 12.25, 1.])
        frame = measure(grid, [-.5, 10., -1.], .05, pose, K)
        self.assertEqual(set(frame), {'depth', 'valid', 'camera_to_world', 'K'})
        self.assertEqual(frame['depth'].shape, (60, 80))
        self.assertTrue(frame['valid'].all())
        np.testing.assert_allclose(frame['depth'][:, :40], .975, atol=1.e-13)
        np.testing.assert_allclose(frame['depth'][:, 40:], .475, atol=1.e-13)
        np.testing.assert_array_equal(frame['K'], K)
        np.testing.assert_array_equal(frame['camera_to_world'][:3, 3], [.025, -12.25, 1.])
        np.testing.assert_array_equal(frame['camera_to_world'][:3, :3],
                                      [[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
        self.assertAlmostEqual(np.linalg.det(frame['camera_to_world']), 1.)

    def test_pitch_against_independent_slab_intersections(self):
        grid = np.zeros((51, 70, 50), bool)
        boxes = [([12, 25, 28], [16, 39, 33]), ([27, 40, 15], [30, 55, 40]),
                 ([35, 11, 20], [40, 50, 49])]
        origin = np.array([-1.301, 3.52, -2.9])
        eye = origin+[.269, 1.52, 1.175]
        pitch = .217
        v, u = np.indices((60, 80))
        a, b = (u-39.5)/40., (v-29.5)/50.
        c, s = np.cos(pitch), np.sin(pitch)
        directions = np.stack([c+b*s, a, s-b*c], axis=2)
        ref = np.full((60, 80), np.inf)
        for lo, hi in boxes:
            grid[tuple(slice(i, j) for i, j in zip(lo, hi))] = True
            d0 = (origin+.05*np.array(lo)-eye)/directions
            d1 = (origin+.05*np.array(hi)-eye)/directions
            front = np.minimum(d0, d1).max(axis=2)
            back = np.maximum(d0, d1).min(axis=2)
            hit = (front > 0.) & (front < back) & (front <= 3.)
            ref[hit] = np.minimum(ref[hit], front[hit])
        frame = measure(grid, origin, .05, camera(eye, pitch), K)
        self.assertTrue(frame['valid'].any() and not frame['valid'].all())
        np.testing.assert_array_equal(frame['valid'], np.isfinite(ref))
        np.testing.assert_allclose(frame['depth'], np.where(np.isfinite(ref), ref, 0.),
                                   rtol=0., atol=1.e-13)

    def test_edges_axial_limit_and_invalid_starts(self):
        grid = np.zeros((63, 6, 5), bool)
        pose = camera([.025, .025, .025])
        grid[1, 0, 0] = grid[0, 1, 0] = grid[2, 2, 0] = True
        frame = measure(grid, np.zeros(3), .05, pose, AXIAL)
        self.assertAlmostEqual(frame['depth'][30, 50], .075)
        self.assertAlmostEqual(frame['depth'][30, 40], .025)
        grid[0, 0, 0] = True
        self.assertFalse(measure(grid, np.zeros(3), .05, pose, AXIAL)['valid'].any())
        outside = camera([-.05, .025, .025])
        self.assertFalse(measure(grid, np.zeros(3), .05, outside, AXIAL)['valid'].any())
        grid.fill(False)
        pose = camera([0., .025, .025])
        for plane, expected in [(61, 0.), (60, 3.)]:
            grid[plane] = True
            frame = measure(grid, np.zeros(3), .05, pose, AXIAL)
            self.assertAlmostEqual(frame['depth'][30, 40], expected)
            self.assertEqual(frame['valid'][30, 40], expected > 0.)
            self.assertFalse(frame['valid'][0, 0])

    def test_negative_axis_on_decimal_grid_boundary(self):
        grid = np.zeros((10, 8, 5), bool)
        pose = camera([.30, .125, .125])
        pose[:3, (0, 2)] *= -1.
        grid[6] = True
        self.assertFalse(measure(grid, np.zeros(3), .05, pose, AXIAL)['valid'].any())
        grid.fill(False)
        grid[2] = True
        f = measure(grid, np.zeros(3), .05, pose, AXIAL)
        self.assertAlmostEqual(f['depth'][30, 40], .15)
        grid[5] = True
        f = measure(grid, np.zeros(3), .05, pose, AXIAL)
        self.assertFalse(f['valid'][30, 40])

    def test_bad_calibration(self):
        grid = np.zeros((2, 2, 2), bool)
        pose = camera([0., 0., 0.])
        for inputs in ((grid.astype(int), [0.]*3, .05, pose, K), (grid, [0.]*3, 0., pose, K),
                       (grid, [0.]*3, .05, pose, np.zeros_like(K)),
                       (grid, [0.]*3, .05, pose @ np.diag([1., -1., 1., 1.]), K)):
            with self.assertRaises(ValueError):
                measure(*inputs)
