import unittest

import numpy as np

from experiments.E4_67C22_segment import retain as e


class RetainTests(unittest.TestCase):
    def test_credit_mass(self):
        bits = np.array([[True, True, False], [False, True, False]])
        mass = e.credit(bits, np.ones(3, bool))
        np.testing.assert_allclose(mass, [.5, 1/6])
        self.assertEqual(e.credit(bits, np.zeros(3, bool)).sum(), 0.)

    def test_stop_before_path(self):
        bits = np.array([[False, True, True], [True, False, False], [False, True, False]])
        halt = np.array([True, False, False])
        np.testing.assert_equal(e.greedy(bits, halt, ~halt), [1, 0, 2])
        np.testing.assert_equal(e.greedy(bits, ~halt, halt), [0, 1, 2])

    def test_no_own_family_supervision(self):
        rng = np.random.default_rng(124)
        x = rng.normal(size=(9, 64, 5))
        y = rng.normal(size=x.shape[:2])
        groups = np.arange(9) % 3
        score, params = e.fit_cross(x, y, groups)
        y[groups == 1] *= -1
        new, coef = e.fit_cross(x, y, groups)
        np.testing.assert_equal(params[1], coef[1])
        np.testing.assert_equal(score[groups == 1], new[groups == 1])
        self.assertFalse(np.array_equal(score, new))

    def test_unobserved_is_not_empty(self):
        # No retained shot. Only the action with an earlier stop proof can extend.
        start = dict(grant=np.array([[[[False], [True]]]]))
        plan = dict(rows=np.array([[0, 0, 0], [0, 0, 1]]))
        target = dict(first=np.full((1, 2), 'UNKNOWN'), index=np.array([[0, 0], [0, 1]]))
        from unittest.mock import patch
        with patch.object(e, 'policies', return_value=[('greedy_64', 'greedy', 0)]):
            output = e.permitted(start, plan, {}, target)
        np.testing.assert_equal(output['greedy_64'], [[False, True]])
