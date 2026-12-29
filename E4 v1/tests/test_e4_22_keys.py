import unittest

import numpy as np

from experiments.E4_22_keys.protocol import action_pairs, segments


class CachePlan(unittest.TestCase):
    def test_intersection(self):
        for cell in 'OWJKV':
            for key in ('k_vision', 'v_vision'):
                touched = np.zeros((2, 6240), dtype=int)
                donor = np.zeros_like(touched)
                for branch, span, active in segments(cell, key):
                    touched[branch, span] += 1
                    donor[branch, span] = active
                self.assertTrue((touched == 1).all())
                expected = np.zeros_like(touched)
                if cell == 'W':
                    expected[:] = 1
                elif cell == 'J' or (cell, key) in [('K', 'k_vision'), ('V', 'v_vision')]:
                    expected[0, :4680] = 1
                np.testing.assert_array_equal(donor, expected)

    def test_held_pose_and_action_sign(self):
        self.assertEqual(action_pairs('R', 'L'), ('LR', 'LL'))
        self.assertEqual(action_pairs('L', 'L'), ('LL', 'LR'))
        self.assertEqual(action_pairs('R', 'R'), ('RR', 'RL'))
        self.assertEqual(action_pairs('L', 'R'), ('RL', 'RR'))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            segments('bad', 'k_vision')
        with self.assertRaises(ValueError):
            segments('K', 'k_txt')
        with self.assertRaises(ValueError):
            action_pairs('O', 'R')
