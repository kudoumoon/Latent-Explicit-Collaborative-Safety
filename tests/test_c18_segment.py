import unittest

import numpy as np

from experiments.E4_67C18_validity.segment import first_entry, select, triggers
from wms.spatial import Body, EPS, distances


class Segment(unittest.TestCase):
    def test_interval(self):
        xyz = np.random.default_rng(18).normal(size=(3000, 3)) + [0, 0, 1.]
        for axis in (np.array([1., 0]), np.array([-.6, .8])):
            entry = first_entry(xyz, axis)
            for length in (.4, .6, .8):
                path = np.array([[0., 0., 1.], [*(length*axis), 1.]])
                self.assertTrue(np.array_equal(entry < length,
                    distances(xyz, path, Body.half) < Body.radius-EPS))

    def test_tangent_and_behind(self):
        xyz = np.array([[.3, Body.radius-EPS, 1.], [-1., 0., 1.], [0., 0., 1.]])
        e = first_entry(xyz, np.array([1., 0.]))
        self.assertTrue(np.isinf(e[:2]).all())
        self.assertEqual(e[2], 0.)

    def test_proposal_is_not_witness(self):
        r = np.full(4, .02)
        t = triggers(np.array([.05, .06, 0., -.1]),
                     np.array([.01, .05, -.002, -.1]), r, r, 2*r, r)
        self.assertEqual(t['segment'].tolist(), [True, False, True, False])
        self.assertEqual(t['strict'].tolist(), [False, False, True, False])

    def test_invalid_ray(self):
        a = np.ones(2)
        with self.assertRaises(ValueError):
            triggers(a, a, a, a, -a, a)

    def test_selection(self):
        a = np.array([3., 2., 2.])
        tiles = np.array([8, 7, 6])
        self.assertEqual(select(a > 0, a, a*0, tiles), 6)
        self.assertEqual(select(a > 0, a, a, tiles), 8)
        self.assertEqual(select(a < 0, a, a, tiles), -1)
