"""Synthetic candidate joins only."""
import unittest

import numpy as np

from experiments.E4_67C14_relations import overlap as o


class Overlap(unittest.TestCase):
    def test_repeated_cells_zero_node_distinct_actors_and_missing(self):
        b = dict(history=np.array([0, 0, 1]), member=np.array([[1, 0], [1, 1], [1, 1]], bool),
                 kinds=np.array([[1, 1], [1, 0]]), tick=np.array([24, 48, -1]),
                 first=np.full((3, 2, 2, 2), -1, dtype=np.int8))
        b['first'][0, 0, 0, 1] = 0
        b['first'][1, 0, 1, 1] = 120
        b['first'][1, 1, 0, 0] = 10
        (fixed, moving), tested = o.retained(b)
        self.assertEqual(moving.sum(), 2)
        self.assertTrue(moving[:, 0, 0].all())
        self.assertTrue(fixed[0, 0, 1])
        self.assertEqual(tested.sum(), 2)
        for i, j in [(0, 1), (2, 0)]:
            b['first'][i, j, 0, 1] = 0
            with self.assertRaisesRegex(ValueError, 'ineligible'):
                o.retained(b)
            b['first'][i, j, 0, 1] = -1

    def test_role_mismatch_unmeasured_and_alarm_disagreements(self):
        motion = np.array([[1, 0, 1, 0], [0, 1, 0, 0]], bool)
        surface = np.array([[1, 1, 0, 1], [0, 0, 0, 0]], bool)
        rank = np.array([1, 12, 0, 144])
        alarm = dict(H=np.array([0, 1, 0, 1], bool), geo=np.array([1, 0, 0, 0], bool))
        row = o.describe(np.ones(4, bool), surface, rank > 0, motion, np.zeros_like(motion),
                         motion.any(0), {'H': rank}, alarm)
        self.assertEqual(row['untested'], 1)
        self.assertEqual(row['surface']['both'], 2)
        self.assertEqual(row['surface']['same_role'], 1)
        self.assertEqual(row['surface']['different_only'], 1)
        self.assertEqual(row['location']['H']['4']['both'], 1)
        self.assertEqual(row['location']['H']['12']['both'], 2)
        self.assertEqual(row['alarms']['scheduled']['H_vs']['geo'],
                         dict(left_only=1, right_only=1, neither=1, both=0))

    def test_scene_numbers_can_differ_but_partition_cannot(self):
        scene = np.array([2, 2, 3, 1])
        np.testing.assert_array_equal(o.partition(scene), o.partition(7-scene))
        self.assertFalse(np.array_equal(o.partition(scene), o.partition(np.arange(4))))
