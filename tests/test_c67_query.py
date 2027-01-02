import unittest
import numpy as np

from experiments.E4_69_system.c67_query import answer, query, span


class TestQuery(unittest.TestCase):
    def test_time(self):
        self.assertEqual([span(i) for i in (6, 9, 12, 18, 24)], [2, 2, 1, 1, 0])

    def test_scope(self):
        xyz = np.full((1560, 3), 8.)
        xyz[[51, 52, 103]] = [.5, 0., 0.]
        q = query(xyz, np.array([1., 0.]))
        self.assertEqual((q['anchor'], q['tick'], q['sites']), (51, 12, [51, 103]))

    def test_distribution_before_mean(self):
        xyz = np.array([[1., 0., 0.], [.5, 0., 0.]])
        move = np.array([1., 0.])
        delta = np.zeros((3, 2, 225, 3))
        delta[0, 0, :2, 0] = [-.4, .4]
        probs = np.zeros((3, 3, 2, 225))
        probs[:, :, :, :2] = .5
        addresses = np.tile(np.arange(225), (2, 1))
        def score(s, t):
            return answer(xyz, move, delta, probs, addresses, s, t)['score']
        self.assertEqual(score([0], [24]), 0.)
        self.assertEqual(score([1], [12]), 1.)
        self.assertEqual(score([0], [12]), 0.)
        self.assertEqual(score([0, 1], [12, 24]), 1.)
        delta[0, 0, 0] = 0
        self.assertEqual(score([0], [24]), .5)
        probs[:, :, 0] = 0
        with self.assertRaises(ValueError):
            score([0], [24])
