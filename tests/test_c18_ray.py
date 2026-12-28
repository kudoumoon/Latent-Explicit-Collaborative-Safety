import unittest

import numpy as np

from experiments.E4_67C18_validity.ray import intersects, ranking, policies


class RayTest(unittest.TestCase):
    def test_behind_known_surface_and_start(self):
        p = np.array([[0., -.25, 1.], [0., .1, 1.], [.9, 0., 2.]])
        mask = intersects(np.array([0., -.3, 1.]), p, np.array([0., 1.]), .6)
        self.assertEqual(mask.tolist(), [False, True, False])

    def test_length_and_height(self):
        start = np.array([.8, -.3, 1.])
        p = np.array([[.8, .5, 1.], [.8, 0., 3.]])
        self.assertEqual(intersects(start, p, np.array([1., 0.]), .4).tolist(), [False, False])
        self.assertEqual(intersects(start, p, np.array([1., 0.]), .8).tolist(), [True, False])

    def test_ties(self):
        m = np.array([[1, 3, 3, 0, 0, 0, 0, 0, 0]])
        h = np.array([[4, 1, 2, 9, 0, 0, 0, 0, 0]])
        self.assertEqual(ranking(m, h, 'count').item(), 1)
        self.assertEqual(ranking(m, h, 'tie').item(), 2)
        self.assertEqual(ranking(m, h, 'visual').item(), 0)

    def test_guard(self):
        a = dict(base=np.array([[['PASS', 'PASS', 'UNKNOWN']]]), H=np.zeros((1, 1, 9)))
        src = dict(request=np.array([[[True, False, False]]]), rank=np.full((1, 1, 3), 8))
        for k in ['RGB', 'H']:
            src['policy_'+k+'_rank'] = np.zeros((1, 1, 3), int)
        x = policies(a, src, np.ones((1, 1, 3, 4, 9), int))
        self.assertEqual(x['H_request'].ravel().tolist(), [True, True, False])
        self.assertEqual(x['ray_rank'].ravel().tolist(), [8, 0, 8])
