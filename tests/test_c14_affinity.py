import unittest

import numpy as np
from experiments.E4_67C14_relations.affinity import association, relations, METHODS, CELLS


class AffinityTest(unittest.TestCase):
    def test_blind_and_missing(self):
        d = np.array([[[-1., 0.], [1., 0.]], [[0., 0.], [2., 0.]]])
        g = np.array([[0., 0.], [-np.inf, -np.inf]])
        geo = association(g, d, None)
        self.assertEqual(geo[0, 0], 0.)
        self.assertFalse(geo[1].any())
        cue = association(g, d, np.array([[0., 1.], [1., 1.]]))
        self.assertGreater(cue[0, 0], .9)
        self.assertFalse(cue[1].any())

    def test_horizontal_coordinates_and_mask(self):
        xyz = np.zeros((13, CELLS, 3))
        xyz[-1, 0] = [.3, .04, -.6]
        xyz[-2, 0, 1] = .5
        valid = np.zeros((13, CELLS), bool)
        valid[:, 0] = True
        data = {k: np.ones_like(xyz) for k in METHODS[1:]}
        out = relations(xyz, valid, np.array([0, 1]), data)
        for x in out.values():
            self.assertFalse(x[:, 0].any() or x[1].any() or x[:, -2].any())
            np.testing.assert_allclose(x[0, -1, :2], [.3, -.6])
