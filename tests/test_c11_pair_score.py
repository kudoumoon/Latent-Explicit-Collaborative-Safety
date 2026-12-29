import unittest
import numpy as np
from experiments.E4_67C11_value import pair_score as score


class SealedScoring(unittest.TestCase):
    def test_direction_challenge(self):
        lock = np.zeros((2, 8, 9), bool)
        lock[0, 0, [0, 8]] = True
        lock[1, 0, [1, 2]] = True
        avail = lock | lock[..., ::-1]
        avail[1, 0, 6] = False
        matched = np.zeros_like(lock)
        matched[0, 0, 0] = matched[1, 0, 1] = matched[1, 0, 2] = True
        fields, delta = score.direction(dict(locked=lock, available=avail, accepted=matched))
        self.assertEqual(fields['missing'].sum(), 1)
        self.assertEqual(fields['symmetric'].sum(), 2)
        self.assertEqual(fields['only_reverse'].sum(), 1)
        np.testing.assert_array_equal(delta.sum(1), [0, 1])

    def test_scene_equal(self):
        v = np.array([0, 0, 1, -1])[:, None, None]
        d = score.compare(v, ['m'], np.array([0, 0, 1, 2]))['m']
        self.assertEqual(d['mean'], 0)
        self.assertEqual(d['leave'], [-.5, .5])
