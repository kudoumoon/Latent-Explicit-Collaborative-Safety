import unittest

import numpy as np

from experiments.E4_68M_relations import historical_challenge as hc


class HistoryCheck(unittest.TestCase):
    def test_clock(self):
        lags = np.concatenate([hc.times(a, b) for a, b in zip(hc.LAGS, hc.LAGS[1:])])
        self.assertEqual(len(lags), 18)
        self.assertFalse(set(lags).intersection([0, 3, 6, 9, 12, 18, 24]))

    def test_competitor_requires_witness(self):
        x = np.array([[[-1, 1]], [[0, 1]], [[1, -1]], [[1, 1]]])
        np.testing.assert_array_equal(hc.votes(x).ravel(), [False, False, True])
        self.assertFalse(hc.resolve(hc.votes(x), np.ones((3, 1), bool))[0])

    def test_independent_intervals(self):
        obs = np.zeros((2, 4, 1, 18), np.int8)
        obs[0, 0, 0, 0] = -1
        obs[0, 1, 0, 0] = 1
        hit = np.zeros((4, 3, 1), bool)
        hit[0, 0] = True
        self.assertTrue(hc.challenge(obs, hit)[1, 0])
        hit[0, 2] = True
        self.assertFalse(hc.challenge(obs, hit)[1, 0])

    def test_hypothesis_motion(self):
        point = np.arange(6).reshape(2, 3).astype(float)
        motion = np.broadcast_to(np.array([24., 12., 6.])[:, None, None], (3, 2, 3))
        past = hc.history(point, motion)
        np.testing.assert_array_equal(past[0], past[2])
        np.testing.assert_array_equal(past[0], past[3])
        np.testing.assert_array_equal(past[1, 1], point)
