import unittest

import numpy as np

from experiments.E4_67C16_value import decision, score


class ScoreTests(unittest.TestCase):
    def test_exact_budget(self):
        x = np.ones((2, 2, 6))
        mask = np.array([[True]*5+[False], [True]+[False]*5])
        q = score.queues(decision.triage(x, mask), mask, 4)
        self.assertEqual(q.sum((1, 2)).tolist(), [5, 5])
        self.assertEqual(score.cutoff_ties(x[1], mask, 4), 1)
        self.assertFalse((q & ~mask).any())

    def test_exposure(self):
        q = np.array([[True, True], [False, True]])
        t = np.array([[[1, 2], [2, -1]], [[0, 2], [1, -1]]])
        self.assertEqual(score.unique_cost(t, q), 3)

    def test_pair(self):
        a = np.array([[True, False], [True, True], [False, True]])
        b = np.array([[False, False], [False, True], [True, True]])
        scene = np.array([0, 0, 1])
        r = score.paired(a, b, scene, np.ones_like(a))
        self.assertEqual((r['gain'], r['loss'], r['macro']), (2, 1, 0.))
        self.assertEqual(r['leave'], [-.5, .5])
