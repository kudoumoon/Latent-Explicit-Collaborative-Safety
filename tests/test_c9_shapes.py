import json
import unittest

import numpy as np

from experiments.E4_67C9_motion.shapes import METHODS, aggregate, compare


def sample(velocity, accel, scores=(-2., -1.), truth=(1, 0)):
    b = np.zeros(34)
    b[2:4] = scores
    y = np.zeros(34, dtype=int)
    y[2:4] = truth
    y[4] = 2
    gate = np.zeros(34, dtype=bool)
    gate[1:5] = True  # Exclude STOP and contact even if the static gate passes.
    v, q = np.zeros((2, len(velocity), 34))
    v[:, 2:4] = np.asarray(velocity).reshape(-1, 2)
    q[:, 2:4] = np.asarray(accel).reshape(-1, 2)
    return compare(b, v, q, y, gate)


class ShapeTests(unittest.TestCase):
    def test_distinct_directions(self):
        # Same D but opposing mean margins. Then same mean but opposing D.
        one = sample([[.0625, -.3125]], [[.1875, -.1875]])
        two = sample([[0., .25]], [[.25, 0.]])
        self.assertTrue(one['methods']['mean']['feasible'])
        self.assertFalse(one['methods']['D']['feasible'])
        self.assertFalse(two['methods']['mean']['feasible'])
        self.assertTrue(two['methods']['D']['feasible'])
        result = aggregate([one, two])
        self.assertEqual(result['vs_D']['mean']['missed'],
                         dict(neither=0, D_only=1, alt_only=1, both=0))
        self.assertEqual(result['vs_bias']['mean']['feasible'],
                         dict(neither=1, bias_only=0, alt_only=1, both=0))
        self.assertEqual(result['methods']['D']['actions'], 4)
        json.dumps(result, allow_nan=False)
        json.dumps([one, two], allow_nan=False)

    def test_empty_source_bias_not_available(self):
        empty = sample([], [])
        for name in METHODS:
            self.assertFalse(empty['methods'][name]['feasible'])
            self.assertFalse(empty['errors'][0]['repair'][name])
        self.assertEqual(aggregate([empty])['vs_D']['bias']['missed']['neither'], 1)

    def test_bias_only_false_alarm(self):
        row = sample([[0., 0.], [0., 0.]], [[0., 0.], [0., 0.]], (1., 2.), (0, 1))
        results = aggregate([row])
        self.assertEqual(results['vs_bias']['velocity']['false']['bias_only'], 1)
        self.assertEqual(results['vs_D']['bias']['false']['alt_only'], 1)
        self.assertEqual(results['methods']['bias']['repairable_false'], 1)

    def test_two_repairs_need_incompatible_signs(self):
        row = sample([[0., 0.]], [[1., -1.]], truth=(1, 1))
        result = aggregate([row])
        self.assertEqual(result['vs_D']['bias']['missed']['both'], 2)
        self.assertEqual(result['vs_D']['bias']['feasible']['alt_only'], 1)
        self.assertEqual(result['methods']['D']['feasible'], 0)

    def test_already_correct_and_zero_boundary(self):
        row = sample([], [], scores=(0., -1.))
        self.assertEqual(row['errors'], [])
        self.assertEqual(aggregate([row])['vs_D']['mean']['feasible']['both'], 1)

    def test_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            compare(np.zeros(34), np.ones((1, 34)), np.ones((2, 34)),
                    np.zeros(34), np.ones(34, dtype=bool))
