import unittest

import numpy as np

from experiments.E4_67C21_review.weights import scores
from experiments.E4_67C21_review.dynamic import AGE


class Eligibility(unittest.TestCase):
    def test_timing_direction(self):
        t = np.array([[AGE, 2., -2.], [-3., 1., 1.]])
        x = np.arange(6).reshape(2, 3)/6.
        w = scores(t, {k+'_risk': x for k in ('H', 'E', 'opposite_H')})
        np.testing.assert_array_equal(w['pending'], [1, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(w['side_swap'], (1.-x[::-1]).ravel())
        np.testing.assert_array_equal(w['side_mean'][:3], w['side_mean'][3:])
        self.assertEqual(w['margin'].argmax(), 3)
        self.assertEqual(w['pending_H'][1], 0.)
        self.assertEqual(w['margin'][0], 0.)

    def test_all_rejected(self):
        w = scores(np.ones((2, 3)), {k+'_risk': np.zeros((2, 3)) for k in ('H', 'E', 'opposite_H')})
        for k in ('pending', 'margin', 'short', 'pending_H'):
            self.assertFalse(w[k].any())
