import unittest

import numpy as np

from experiments.E4_68M_relations import stationary_reference as sr


class ReferenceTests(unittest.TestCase):
    def test_same_point_fixed_order(self):
        d = np.array([[1, 4, 13, 4], [4, 1, 6, 7]])
        z = np.array([[1, 1, 2, 3], [1, 1, 2, 3]])
        np.testing.assert_array_equal(sr.baseline(d, z), [2, 5])

    def test_group_pair_validity(self):
        group = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
        label = np.array([0, 1, 3, 1, 0, 1, 2, 3, 0, 1])
        i, j, w = sr.space_pairs(np.array([0, 0, 1]), group, label)
        np.testing.assert_array_equal(i, [0, 4, 4, 8])
        np.testing.assert_array_equal(j, [1, 3, 5, 9])
        np.testing.assert_allclose(w, [.25, .125, .125, .5])

    def test_basis(self):
        rng = np.random.default_rng(6855)
        f = rng.normal(size=(8, 20))
        d, z = rng.normal(size=(2, 8, 4))
        for mode in sr.MODES:
            x = sr.design(f, d, z, mode)
            theta = rng.normal(size=x.shape[1]+1)
            y = sr.score(x, theta, mode != 'unanchored')
            np.testing.assert_allclose(y, x @ theta[1:]+theta[0])

    def test_axis_balance(self):
        ac = (np.array([0]), np.array([1]), np.array([1.]))
        sp = (np.array([0, 1]), np.array([2, 3]), np.array([.5, .5]))
        self.assertEqual(sr.losses(ac, sp, 'anchor')[2].sum(), 2.)
        self.assertEqual(sr.losses(ac, sp, 'action')[2].sum(), 1.)
        self.assertEqual(sr.losses(ac, sp, 'space')[2].sum(), 1.)
