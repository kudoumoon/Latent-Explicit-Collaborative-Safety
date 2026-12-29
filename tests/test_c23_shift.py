import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C18_validity import panel
from experiments.E4_67C23_relation import shift as c


class Shift(unittest.TestCase):
    def test_distinct_layouts_and_rig(self):
        self.assertEqual(len(set(c.LAYOUTS)), 24)
        self.assertTrue(set(c.ANGLES).isdisjoint(a for a, _, _ in panel.FAMILIES))
        self.assertTrue(set(c.DISTANCES).isdisjoint((x, y) for _, x, y in panel.FAMILIES))
        self.assertFalse(np.intersect1d(c.RADII, panel.RADII).size)
        np.testing.assert_array_equal(c.sensor.THETA, c.seg.b.THETA)

    def test_old_fixture_sensor_and_continuous_score(self):
        world, _ = c.sensor._history(0)
        cols = np.arange(831, -1, -1)
        for name, speed in c.SPEEDS.items():
            for stamp in (0., .375, .625):
                expected = c.sensor.observe(0, name, stamp, cols)
                np.testing.assert_array_equal(c.observe(world, speed, stamp, cols), expected)
            gap = c.reference([world], speed)[0]
            for side, length in np.ndindex(2, 3):
                expected = [c.sensor.gap(0, name, side, length, q) for q in (None, -1, .5, .75)]
                np.testing.assert_allclose(gap[side, length], expected, atol=1e-14, rtol=0.)
        for invalid in ([1, 1], [-1], [832]):
            with self.assertRaises(ValueError):
                c.observe(world, 0., .375, invalid)

    def test_start_permission(self):
        labels = np.array(['UNKNOWN', 'PASS', 'REJECT', 'UNKNOWN'])
        valid = c.eligible(labels, np.array([False, True, True, True]))
        np.testing.assert_array_equal(valid, [[3]])

    def test_projection_removes_one_predecessor(self):
        # Seventeen distinct exclusions. Source zero cannot reach any successor.
        cols = np.arange(64)
        path = np.ones(17, bool)
        halt = np.arange(17) == 1
        successors = np.arange(17) > 0
        bits = np.eye(64, 17, dtype=bool)

        def possible(axis, keep, points):
            return ~bits[keep].any(0)

        def connect(sources, dest):
            return sources & dest & successors

        def carry(j, q, t, left, stamp):
            return connect(left, successors)

        with patch.object(c.seg, 'necessary', return_value=path), \
             patch.object(c.retain, 'exclusions', return_value=bits), \
             patch.object(c.seg, 'possible', side_effect=possible), \
             patch.object(c.projection, 'connect', side_effect=connect), \
             patch.object(c.renew, 'carry', side_effect=carry):
            choices, grant, costs = c.select((0., 1.), 0, cols, cols, path, halt, False)
        self.assertEqual(costs, (1, 17, 16))
        self.assertFalse(grant['none'])
        self.assertTrue(grant['e2'] and grant['e3'] and grant['full'])
        self.assertIn(0, choices['e2'])
        np.testing.assert_array_equal(np.sort(choices['e3']), np.arange(1, 17))

    def test_pattern_uses_second_response_and_old_permission(self):
        plan = dict(old=np.array([False, False]), columns=np.zeros((2, 64), int),
                    path=np.ones((2, 1), 'u1'), halt=np.zeros((2, 1), 'u1'))
        cols = np.arange(64)
        xyz = np.ones((64, 3))

        def key(i, second):
            return c.pattern(np.array([0., 1.]), 0, plan, i, xyz, cols, second)

        self.assertEqual(key(0, xyz), key(1, xyz))
        self.assertNotEqual(key(0, xyz), key(1, xyz*2))
        plan['old'][1] = True
        self.assertNotEqual(key(0, xyz), key(1, xyz))
