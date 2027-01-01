import unittest

import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import point_support as ps


class Support(unittest.TestCase):
    def test_joint_likelihood(self):
        group, start = ps.group_indices(np.array([2, 1, 2]))
        rng = np.random.default_rng(4)
        args = (rng.normal(size=(5, 3)), group, start, np.array([0, 1, 1]),
                np.ones(3)/3, np.array([-1, 0, 1, 1, 0]), np.array([0, .25, .25, .25, .25]))
        error = check_grad(lambda t: ps.objective(t, *args)[0],
                           lambda t: ps.objective(t, *args)[1], rng.normal(size=4))
        self.assertLess(error, 1.e-6)

    def test_ignores_uncertainty(self):
        target = ps.point_targets(np.array([1, 1, 1, 0, 1], bool),
                                  np.array([.001, .002, -.004, np.nan, -.01]),
                                  np.array([.001, .002, -.003, np.nan, .01]))
        np.testing.assert_array_equal(target, [-1, 0, 1, 0, -1])

    def test_fit_size(self):
        theta, _ = ps.learn(np.zeros((3, 0)), np.array([2, 1]), np.array([1, 2]),
                            np.array([1, 0]), np.array([1, -1, 0]), False)
        self.assertAlmostEqual(theta[0], -.5*np.log(2), places=5)

    def test_split_cannot_strengthen(self):
        xyz = np.zeros((1560, 3))
        sites = np.arange(3)
        sub = ps.subgroup_indices(xyz, sites, np.array([1, 0, 1], bool))
        self.assertEqual(len(sub), 2)
        scores = np.array([[1., 2., 3.], [3., 2., 1.]])
        self.assertTrue((ps.edit(scores, sub) < ps.edit(scores, [sites])).all())
        np.testing.assert_array_equal(ps.edit(scores, []), 0.)

    def test_mixed_order(self):
        labels = np.array([0, 1, 2, 3, 0, 1, 1])
        y = ps.local_order(np.array([1, 1, -5, 10, 0, 1, 1]), labels,
                           np.array([0, 1]), np.array([0]*4+[1]*3), np.array([2, 3]))
        self.assertEqual(y['comparisons'], 3)
        self.assertEqual(y['macro'], .25)
        self.assertIsNone(ps.local_order(np.ones(7), np.full(7, 2), None, np.arange(7), None)['macro'])

    def test_coherent_trajectory(self):
        x = ps.point_context(np.zeros((3, 3)), np.ones((3, 3, 3)), np.array([[0, 1]]))
        np.testing.assert_array_equal(x[:, 0], [1, 1, 0])
        np.testing.assert_array_equal(x[:, 1:], 0.)

    def test_score_columns(self):
        x = np.tile(np.arange(27.), (3, 1))
        for mode in ps.modes('hy'):
            y = ps.design('hy', mode, x)
            self.assertTrue(np.isfinite(y).all())
        self.assertEqual(ps.design('hy', 'wrong', x)[0, 8], 14)
        self.assertEqual(ps.design('geometry', 'joint', x).shape[1], 8)
        self.assertEqual(ps.design('hy', 'edge', x).shape[1], 21)
