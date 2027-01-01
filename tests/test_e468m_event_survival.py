import unittest

import numpy as np

from experiments.E4_68M_relations import event_survival as ev


class EventSurvival(unittest.TestCase):
    def test_event_limits(self):
        w = np.array([[.8, .2], [.2, .8], [.4, .6]])
        response = np.array([[1., 0.]]*3)
        masks, _ = ev.aggregate(w, response, np.array([0, 0, 1]), np.zeros(3, int))
        self.assertEqual(masks['point'].tolist(), [False, True, True])
        self.assertEqual(masks['group'].tolist(), [False, False, True])
        self.assertFalse(masks['action'].any())

    def test_union_not_witness(self):
        w = np.array([[.4, .6, 0.], [.4, .6, 0.]])
        r = np.array([[1., 0., 0.], [0., .7, 0.]])
        g = np.zeros(2, int)
        masks, _ = ev.aggregate(w, r, g, g)
        self.assertTrue(masks['group'].all())
        self.assertFalse(masks['joint'].any())
        self.assertTrue(masks['shared'].all())

    def test_isolation(self):
        xyz = np.zeros((1, 1560, 3))
        xyz[0, 2] = [.3, 0., 0.]
        rows = np.array([[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 2, 1]])
        g, a, _ = ev.cluster(rows, xyz)
        self.assertEqual(g.tolist(), [0, 0, 1, 2])
        self.assertEqual(a.tolist(), [0, 0, 0, 1])

    def test_singleton(self):
        g = np.arange(2)
        masks, _ = ev.aggregate(np.eye(2), np.eye(2), g, g)
        self.assertTrue(all(not v.any() for v in masks.values()))
