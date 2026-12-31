import unittest

import numpy as np

from experiments.E4_68M_relations import consequence_score as s


class Scoring(unittest.TestCase):
    def test_hold_other_source(self):
        hit = [np.zeros((2, 1, 3), bool)]
        p, a = s.estimate(hit, [np.ones((2, 3))], [(np.ones(2), -np.ones(2))],
                          np.array([[0.], [.8]]), np.array([[True], [False]]))
        self.assertTrue(a.all())
        self.assertLess(p[0, 0], .5)
        self.assertGreater(p[1, 0], .8)

    def test_pairs(self):
        label = np.array([[[0, 1, 0, 2, 3], [0, 0, 0, 0, 0]]])
        d = np.array([[[1., 2., 2., -5., 0.], [1., 2., 4., 5., 6.]]])
        h, a, auc = s.discriminative(d, label)
        self.assertEqual(h.tolist(), [0])
        self.assertEqual(a.tolist(), [0])
        self.assertAlmostEqual(float(auc[0]), .75)

    def test_order(self):
        order = s.nomination(np.array([[[0, 1], [0, 0], [1, 1]]], bool), np.array([[.87, .3]]))
        self.assertEqual(order.tolist(), [[1, -1, 0]])

    def test_gap(self):
        p = np.array([[[1., 0., 0.]]])
        act = np.array([[[0., 0., 0.], [.7, 0., 0.]]])
        d = s.action_gap(p, np.zeros((1, 1)), act, -.2*p)
        np.testing.assert_allclose(d, [[[.6], [-.1]]], atol=1.e-12)
