"""Synthetic regression checks for the C11 frozen-logit history fit."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from experiments.E4_67C11_value import offset


def sample():
    x = np.array([[0., 0., 0.], [4., 0., 0.], [3., 0., .1],
                  [0., 0., .3], [2., 0., .4], [5., 0., .2]])
    y = np.array([0, 1, 1, 0, 1, 0])
    base = np.array([1., -.7, .1, 1.2, -.1, .3])
    return x, y, base


class Offset(unittest.TestCase):
    def test_raw_export_matches_independent_newton(self):
        x, y, base = sample()
        for a in (x, y, base):
            a.setflags(write=False)
        beta, stats = offset.fit(x, y, base)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats['frozen_indices'], [1])
        self.assertEqual(beta[1], 0.)
        self.assertEqual((x @ beta)[0], 0.)
        self.assertLessEqual(stats['grad_inf'], 1e-6)
        # In raw coordinates the diagonal penalty is weighted by column energy.
        z = x[:, [0, 2]]
        penalty = .01*np.diag((z*z).sum(0))
        b = np.zeros(2)
        for _ in range(12):
            prob = expit(base + z @ b)
            grad = z.T @ (prob-y) + penalty @ b
            hess = z.T @ ((prob*(1-prob))[:, None]*z) + penalty
            b -= np.linalg.solve(hess, grad)
        np.testing.assert_allclose(beta[[0, 2]], b, atol=1e-6)
        objective = (np.logaddexp(0., (1-2*y)*(base+z @ b)).sum()+.5*b @ penalty @ b)/len(y)
        self.assertAlmostEqual(stats['objective'], objective, places=11)

    def test_zero_design_preserves_base_exactly(self):
        x, y, base = sample()
        x.fill(0.)
        beta, stats = offset.fit(x, y.astype(float), base)
        json.dumps(stats, allow_nan=False)
        self.assertTrue(stats['zero_design'])
        self.assertEqual(stats['frozen'], x.shape[1])
        np.testing.assert_array_equal(beta, np.zeros(3))
        np.testing.assert_array_equal(base+x @ beta, base)
        self.assertAlmostEqual(stats['objective'], np.logaddexp(0., (1-2*y)*base).mean())

    def test_small_and_constant_nonzero_columns_remain_active(self):
        x, y, base = sample()
        x[:, 1] = 1.
        beta, _ = offset.fit(x, y, base)
        scaled = x*[1e-200, 2., -1e180]
        other, stats = offset.fit(scaled, y.astype(np.float32), base)
        self.assertEqual(stats['frozen'], 0)
        np.testing.assert_allclose(scaled @ other, x @ beta, atol=1e-8)

    def test_invalid_inputs_fail(self):
        x, y, base = sample()
        for args in [(x[:, 0], y, base), (x.astype('f'), y, base), (x*np.nan, y, base),
                     (x[:0], y[:0], base[:0]), (x, y[:, None], base), (x, y+.2, base),
                     (x, y*0, base), (x, y*2, base), (x, y, base[:, None]),
                     (x, y, base[:-1]), (x, y, base*np.inf)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                offset.fit(*args)

    def test_solver_failure_and_false_success(self):
        with patch.object(offset, 'minimize') as solve:
            result = solve.return_value
            result.success = False
            result.message = 'iteration limit'
            with self.assertRaisesRegex(ValueError, 'iteration limit'):
                offset.fit(*sample())
            result.success = True
            result.x = np.full(2, 100.)
            with self.assertRaisesRegex(ValueError, 'stationarity'):
                offset.fit(*sample())


if __name__ == '__main__':
    unittest.main()
