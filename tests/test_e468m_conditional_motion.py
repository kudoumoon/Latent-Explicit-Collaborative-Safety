import unittest

import numpy as np
from scipy.optimize import check_grad

from experiments.E4_68M_relations import conditional_motion as cm


class ConditionalMovement(unittest.TestCase):
    def test_constant_motion(self):
        x = np.arange(12.).reshape(4, 1, 1, 3)*np.array([24, 12, 6])[None, :, None, None]
        for k in (6, 12):
            np.testing.assert_array_equal(cm.uniform(x, k), x)
            np.testing.assert_array_equal(cm.uniform(x*0., k), 0.)

    def test_no_background_or_unknown(self):
        h = np.array([1]*5+[2]*2)
        a = np.array([0, 1, 2, 3, 4, 0, 1])
        p = np.array([4]*7)
        y = np.array([0, 1, 1, 2, 3, 1, 0])
        i, j, w = cm.pairs(h, a, p, y)
        np.testing.assert_array_equal(i, [0, 0, 6])
        np.testing.assert_array_equal(j, [1, 2, 5])
        np.testing.assert_allclose(w, [.25, .25, .5])

    def test_pair_gradient(self):
        rng = np.random.default_rng(7)
        g, start = cm.ps.group_indices(np.array([2, 1, 2]))
        x = rng.normal(size=(5, 3))
        args = ((x, g, start, np.array([1, 0, 0]), np.ones(3)/3,
                 np.array([1, 0, 0, 0, -1]), np.array([.25, .25, .25, .25, 0.])),
                x[:1]-x[3:4], np.ones(1))
        err = check_grad(lambda t: cm.cost(t, *args)[0], lambda t: cm.cost(t, *args)[1],
                         rng.normal(size=4))
        self.assertLess(err, 1.e-6)

    def test_shared_visual_shift(self):
        x = np.arange(60).reshape(3, 20)
        x[2, 8:14] = x[0, 8:14]
        y = cm.shifted(x, np.ones(3, int), np.array([2, 8, 2]))
        np.testing.assert_array_equal(y[:, 8:14], x[[1, 0, 1], 8:14])
        np.testing.assert_array_equal(y[:, :8], x[:, :8])

    def test_no_motion_no_interaction(self):
        x = np.random.default_rng(2).normal(size=(5, 20))
        y = cm.design(x, np.zeros((5, 3)), 'relation_rank')
        np.testing.assert_array_equal(y[:, 14:], 0.)
        np.testing.assert_array_equal(y[:, :14], x[:, :14])
