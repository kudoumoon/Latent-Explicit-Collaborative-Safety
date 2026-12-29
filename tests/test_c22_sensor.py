from dataclasses import replace
import unittest

import numpy as np

from experiments.E4_61_exchange import scene
from experiments.E4_67C18_validity import panel
from experiments.E4_67C22_segment import sensor
from wms.spatial import EPS


def reference_row(group, event, sides, speed, t):
    """Full C19-E1 renderer, including row extraction at the original pixel."""
    w, travel = panel.setup(group)
    frame = panel.at(w, event, travel, 12)
    centers = frame.centers+speed*t*w.axes[sides]
    pose = w.poses.copy()
    rows = []
    for a in np.deg2rad([-20., 20.]):
        c, s = np.cos(a), np.sin(a)
        pose[8, :3, :3] = [[c, 0., s], [-s, 0., c], [0., -1., 0.]]
        moved = replace(frame, centers=centers, poses=pose)
        depth = scene._render(moved, 8, 416, 480)[1][239]
        f = panel.c4.K[0, 0]
        slope = (np.arange(416)+.5-208)/(f*416/832)
        rays = np.stack((s+c*slope, c-s*slope), -1)
        rows.append(np.column_stack((rays*depth[:, None]+[0., -.3], 1.+.5*depth/f)))
    return np.concatenate(rows)


class DepthRig(unittest.TestCase):
    def test_common_start_and_rays(self):
        ref = reference_row(0, 'static', [0, 1], 0., 0.)
        for branch in sensor.SCENARIOS:
            xyz = sensor.observe(0, branch, 0.)
            np.testing.assert_array_equal(xyz, ref)
            off = xyz[:, :2]-sensor.CAMERA
            np.testing.assert_allclose(np.arctan2(*off.T), sensor.THETA, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(sensor.observe(0, 'fixed', .625), ref)
        self.assertFalse(np.array_equal(sensor.observe(0, 'inward', .625), ref))

    def test_selected_rays_after_removal_and_translation(self):
        # The second post keeps direction 1 when direction 0 was removed.
        reference = reference_row(2, 'remove0', [1], -.1, .625)
        full = sensor.observe(21, 'inward', .625)
        np.testing.assert_array_equal(full, reference)
        selected = np.array([831, 100, 415, 416, 3, np.argmin(full[:, 1])])
        part = sensor.observe(21, 'inward', .625, selected)
        np.testing.assert_array_equal(part, reference[selected])
        moved = reference_row(1, 'retreat0', [0, 1], .1, .137)
        np.testing.assert_array_equal(sensor.observe(16, 'outward', .137), moved)

    def test_caller_cannot_mutate_history(self):
        first = sensor.observe(5, 'fixed', 0.)
        expected = first.copy()
        first[:] = 0.
        sensor.axes(5)[:] = 0.
        np.testing.assert_array_equal(sensor.observe(5, 'fixed', 0.), expected)
        np.testing.assert_allclose(np.linalg.norm(sensor.axes(5), axis=1), 1.)

    def test_bounds(self):
        for bad in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                sensor.observe(0, 'fixed', bad)
        for bad in ([-1], [832], [1, 1], [4.3]):
            with self.assertRaises(ValueError):
                sensor.observe(0, 'fixed', 0., bad)
        with self.assertRaises(ValueError):
            sensor.observe(108, 'fixed', 0.)
        with self.assertRaises(ValueError):
            sensor.observe(0, 'unregistered', 0.)


class ContinuousGap(unittest.TestCase):
    def test_original_action_and_no_start(self):
        self.assertAlmostEqual(sensor.gap(0, 'fixed', 0, 1), 0.)
        self.assertAlmostEqual(sensor.gap(0, 'inward', 0, 2), -.208)
        self.assertAlmostEqual(sensor.gap(0, 'inward', 0, 2, -1), .5)
        self.assertAlmostEqual(sensor.gap(0, 'inward', 0, 2, 0.), .4)
        for bad in (-.01, .751, np.nan):
            with self.assertRaises(ValueError):
                sensor.gap(0, 'fixed', 0, 1, bad)

    def test_penetration_during_braking_with_legal_endpoints(self):
        # Outward motion matches the slowing body at t=.96875 s.
        p, b, h = sensor.gap_parts(0, 'outward', 0, 2, .75)
        self.assertGreater(p, EPS)
        self.assertAlmostEqual(b, -.0015625)
        self.assertAlmostEqual(h, 0.)
        self.assertAlmostEqual(sensor.gap(0, 'outward', 0, 2, .75), b)

    def test_penetration_after_braking(self):
        p, b, h = sensor.gap_parts(0, 'inward', 0, 2, .51)
        self.assertGreater(min(p, b), EPS)
        self.assertAlmostEqual(h, -.008)
        self.assertAlmostEqual(sensor.gap(0, 'inward', 0, 2, .51), h)

    def test_continuous_deadline(self):
        self.assertAlmostEqual(sensor.last_stop(0, 'inward', 0, 2), .50125)
        self.assertEqual(sensor.last_stop(3, 'inward', 0, 2), .75)
        for branch in sensor.SCENARIOS:
            q = sensor.last_stop(0, branch, 0, 2)
            self.assertTrue(0. < q < .75)
            self.assertAlmostEqual(sensor.gap(0, branch, 0, 2, q), -EPS, places=12)
            self.assertLess(sensor.gap(0, branch, 0, 2, q+1.e-6), -EPS)
            self.assertGreater(sensor.gap(0, branch, 0, 2, q-1.e-6), -EPS)
