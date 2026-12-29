from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C9_motion.prepare import sha
from experiments.E4_67C10_evidence import specificity as sp


class TestSpecificity(unittest.TestCase):
    def test_availability_partition_including_overlap(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [9, 1, 0], [0, 1, 3]])
        u = np.array([0, 0, 1, 1, 3, 1])
        v = np.array([0, 1, 1, 3, 4, 2])
        labels, eligible = sp.availability(points, u, v)
        np.testing.assert_array_equal(np.stack(list(labels.values())), np.eye(6, dtype=bool))
        np.testing.assert_array_equal(eligible, [0, 0, 0, 0, 1, 1])
        self.assertEqual(sp.counts_by_scene(labels, np.array([0, 0, 1, 1, 1, 1]))['by_scene'],
                         [[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1]])

    def test_shared_and_missed_are_not_exclusive(self):
        points = np.array([[3, 7, 0, 0], [0, 1, 1, 0]])
        for addr, active in [([0, 2], ['correct', 'own_both']), ([2, 0], ['reverse', 'own_none']),
                             ([1, 1], ['same', 'shared', 'own_both']),
                             ([0, 1], ['shared', 'own_both']), ([0, 3], ['own_one']),
                             ([3, 3], ['same', 'own_none'])]:
            for u, v in [(0, 1), (1, 0)]:
                flags = sp.outcomes(points, np.array([u]), np.array([v]), np.array(addr))
                self.assertCountEqual([k for k, value in flags.items() if value[0]], active)

    def test_scene_weight_and_missing_denominators(self):
        scene = np.array([0, 0, 1, 2])
        delta = np.array([1, 1, -1, 0])
        eligible = np.array([1, 1, 1, 0], bool)
        self.assertEqual(sp.scene_effect(delta, eligible, scene),
                         dict(scenes=2, wins=1, losses=1, mean=0., leave_range=[-1., 1.]))
        self.assertIsNone(sp.scene_effect(delta, scene == 0, scene)['leave_range'])
        self.assertIsNone(sp.scene_effect(delta, scene < 0, scene)['mean'])

    def test_replay_checks_both_rotations_and_raw_counts(self):
        counts = np.zeros((1, 3, 1, 3), np.uint8)
        counts[0, 0, 0] = [9, 1, 0]
        q = np.zeros((1, 3, 1, 3))
        q[0, :, 0, 0] = [0, 1, 2]
        checked = np.zeros_like(q)
        checked[0, 0, 0] = [9, 0, 1]
        cases = dict(proposals_H=q, replay_H=checked)
        result = dict(all=dict(hits=1, swapped_hits=[0, 1]))
        np.testing.assert_array_equal(sp.replay(counts, cases, 'H', result), [0, 1, 2])
        for bad in [[1, 0, 1], [9, 1, 0]]:
            checked[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                sp.replay(counts, cases, 'H', result)

    def test_registered_requires_original_receipt_and_success(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sp, 'REGISTRY', Path(tmp)):
            root = Path(tmp)
            (root/'E').mkdir()
            (root/'done.json').write_text('{}')
            pin = sha(root/'done.json')
            (root/'E/runs.csv').write_text('task,exit,evidence_sha256\nexample,0,'+pin+'\n')
            (root/'exit').write_text('0')
            self.assertEqual(sp.registered(root, 'E', 'example'), pin)
            (root/'exit').write_text('1')
            with self.assertRaises(ValueError):
                sp.registered(root, 'E', 'example')
            (root/'exit').write_text('0')
            (root/'done.json').write_text('{"changed": true}')
            with self.assertRaises(ValueError):
                sp.registered(root, 'E', 'example')
