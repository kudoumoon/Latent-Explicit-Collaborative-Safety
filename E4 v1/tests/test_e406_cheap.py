"""Independent fixtures for the E4.06 measurement controls."""
import unittest

import numpy as np

from experiments.E4_02_history import scene
from experiments.E4_06_margin import cheap


class MeasurementTests(unittest.TestCase):
    def test_extreme_depths_and_order(self):
        for world in 'OLR':
            room = scene._room(801, world)
            obs = list(scene._observations(room))
            actual = cheap.rays(obs)
            expected = tuple(room.near if world == side else room.half_width for side in 'LR')
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            self.assertEqual(np.asarray(actual).nbytes, cheap.RAY_BYTES)

    def test_missing_ray_is_not_a_distance(self):
        obs = list(scene._observations(scene._room(802, 'L')))
        obs[6].valid[29, 79] = False
        with self.assertRaises(ValueError):
            cheap.rays(obs)

    def test_native_rgb_and_mirror(self):
        video = scene.render(803, 'L')
        video.setflags(write=False)
        measured = cheap.parallax(video)
        self.assertEqual(measured, cheap.parallax(video[:, :, ::-1]))
        self.assertEqual(measured['reason'], 'ok')
        self.assertEqual(measured['bytes'], 40)
        self.assertGreater(measured['count'], 1)
        self.assertAlmostEqual(measured['distance_m'], scene._room(803, 'L').near, delta=.01)

    def test_edge_position_and_direction(self):
        video = np.zeros((13, 480, 832, 3), dtype=np.uint8)
        # Only one asymmetric channel and row. Farther from the wall along Y,
        # the same lateral edge moves closer to the center of the image.
        video[3, 202, 416 + 350, 1] = 1
        video[6, 41, 416 + 250, 2] = 1
        video[6, 0, -1, 0] = 1
        result = cheap.parallax(video)
        self.assertEqual(result['count'], 2)
        expected = .35 / ((640 * 480 / 720) * (1 / 250.5 - 1 / 350.5))
        self.assertAlmostEqual(result['distance_m'], expected)

    def test_unsolved_cases_reported(self):
        video = np.zeros((13, 480, 832, 3), dtype=np.uint8)
        for ticks, reason in [([], 'insufficient_visible_frames'),
                              ([3], 'insufficient_visible_frames'),
                              ([3, 9], 'no_baseline'),
                              ([3, 6], 'nonpositive_parallax')]:
            video.fill(0)
            video[ticks, 100, 800, 1] = 1
            self.assertEqual(cheap.parallax(video),
                             dict(distance_m=None, count=len(ticks), bytes=40, reason=reason))
        with self.assertRaises(ValueError):
            cheap.parallax(video[:12])
