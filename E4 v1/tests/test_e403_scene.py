"""Sensor checks using only the off-panel fixture 111."""
import unittest

import numpy as np

from experiments.E4_02_history import scene as room
from experiments.E4_03_spin import scene


class SpinObservationTests(unittest.TestCase):
    def test_paired_sensor_and_axial_depth(self):
        dx, dz, _ = room._rays(80, 60)
        original = room.render(111, 'O')
        for tick, y in enumerate(room.Y):
            background, _ = room._intersect(room._room(111, 'O'), y, dx, dz)
            self.assertGreater(background.min(), 1.4)
            for side in (1, -1):
                rgb, depth = scene.observation(111, side, 1, tick)
                other, paired = scene.observation(111, side, -1, tick)
                self.assertEqual((rgb.shape, rgb.dtype), ((480, 832, 3), np.uint8))
                self.assertEqual((depth.shape, depth.dtype), ((60, 80), np.float64))
                self.assertEqual(depth.tobytes(), paired.tobytes())
                t = tick / 24.
                center = np.array([side*.60, .24-y, .50-4.905*t*t])
                hit = depth < 1.4
                # Independent point-to-ray distance and first-surface check.
                proj = center[0]*dx + center[1] + center[2]*dz
                dist2 = center @ center - proj**2/(1 + dx**2 + dz**2)
                np.testing.assert_array_equal(hit, (proj > 0) & (dist2 <= .01))
                np.testing.assert_array_equal(depth[~hit], background[~hit])
                points = np.stack([dx*depth, depth, dz*depth], axis=-1)[hit]
                np.testing.assert_allclose(np.linalg.norm(points - center, axis=1), .1, atol=1e-12)
                self.assertTrue(np.all(((points - center)*points).sum(axis=1) <= 0))
                if tick in (0, 12):
                    self.assertFalse(hit.any())
                    np.testing.assert_array_equal(rgb, original[0])
                    np.testing.assert_array_equal(other, original[0])
                if tick in (4, 6, 8):
                    self.assertTrue(hit.any())
                    self.assertTrue((rgb != other).any())
                    away = slice(0, 416) if side == 1 else slice(416, 832)
                    np.testing.assert_array_equal(rgb[:, away], original[tick, :, away])

    def test_material_rotates_about_positive_x(self):
        tick = 6
        t = tick / 24
        dx, dz, _ = room._rays(832, 480)
        for side in (-1, 1):
            center = np.array([side*.60, .24-room.Y[tick], .50-4.905*t*t])
            v, u = 151, 416 + side*272
            ray = np.array([dx[0, u], 1., dz[v, 0]])
            near = min(np.roots([ray @ ray, -2*ray @ center, center @ center - .01]))
            normal = (near*ray-center) / .1
            for sign in (-1, 1):
                rgb, _ = scene.observation(111, side, sign, tick)
                body = normal.copy()
                yz = complex(*normal[1:]) * np.exp(-1j*sign*19.25*t)
                body[1:] = yz.real, yz.imag
                np.testing.assert_array_equal(rgb[v, u], scene._pigment(111, body[None])[0])

    def test_only_observed_ticks(self):
        for bad in ((1, 1, 13), (1, 1, -1), (0, 1, 1), (1, 0, 1)):
            with self.assertRaises(ValueError):
                scene.observation(111, *bad)
