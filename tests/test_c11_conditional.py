"""Synthetic D3 checks against explicit subsets of eligible arms."""
from itertools import combinations, product
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from experiments.E4_67C11_value import conditional, offset


def sample():
    rng = np.random.default_rng(42)
    groups = np.array([[1, 4, 0], [2, 5, 3]])
    y = np.full((6, 34), -1, dtype=np.int8)
    y[groups[0], :27] = np.array(list(product((-1, 0, 1), repeat=3))).T
    x = rng.normal(size=(*y.shape, 4))
    x[..., 0] = 1.-y
    x[..., 1] = 1.
    x[..., 2] = 0.
    return x, y, rng.normal(size=y.shape), groups


def enumerate_loss(score, y, groups):
    total = 0.
    for group in groups:
        for column in range(34):
            valid = group[y[group, column] >= 0]
            positive = valid[y[valid, column] == 1]
            subsets = [sum(score[i, column] for i in indices)
                       for indices in combinations(valid, len(positive))]
            total += logsumexp(subsets)-score[positive, column].sum()
    return total/(34*len(groups))


class Conditional(unittest.TestCase):
    def test_all_arm_patterns_and_logit_derivatives(self):
        _, y, base, groups = sample()
        valid = y >= 0
        terms, counts = conditional._strata(y, groups)
        self.assertEqual(counts, [[42], [3, 3], [3, 6, 3], [1, 3, 3, 1]])
        loss, grad = conditional._conditional(base[valid], terms, 68)
        self.assertAlmostEqual(loss, enumerate_loss(base, y, groups), places=14)
        step = 1e-5
        for cell, derivative in zip(zip(*np.nonzero(valid)), grad):
            delta = np.zeros_like(base)
            delta[cell] = step
            diff = enumerate_loss(base+delta, y, groups)-enumerate_loss(base-delta, y, groups)
            self.assertAlmostEqual(derivative, diff/(2*step), delta=1e-10)
        # A shared action-specific shift cancels only in the conditional term.
        base[groups] += np.arange(68).reshape(2, 1, 34)*100.
        shifted, other = conditional._conditional(base[valid], terms, 68)
        self.assertAlmostEqual(loss, shifted, places=12)
        np.testing.assert_allclose(grad, other, atol=1e-13)

    def test_full_objective_and_stationarity_in_raw_coordinates(self):
        x, y, base, groups = sample()
        for a in (x, y, base, groups):
            a.setflags(write=False)
        beta, stats = conditional.fit(x, y, base, groups)
        json.dumps(stats, allow_nan=False)
        self.assertLess(beta[0], 0.)
        self.assertEqual(beta[2], 0.)
        self.assertEqual(stats['frozen_indices'], [2])
        self.assertEqual(stats['candidates'], 54)
        self.assertEqual(stats['conditional_denominator'], 68)
        self.assertEqual(stats['informative_groups'], 12)
        self.assertLessEqual(stats['grad_inf'], 1e-6)
        valid = y >= 0

        def objective(b):
            score = base + x @ b
            bce = np.logaddexp(0., (1.-2.*y[valid])*score[valid]).mean()
            penalty = .005*np.mean((x[valid]*b)**2, axis=0).sum()
            return bce + enumerate_loss(score, y, groups) + penalty

        self.assertAlmostEqual(stats['objective'], objective(beta), places=13)
        self.assertAlmostEqual(stats['objective'], stats['bce']+stats['conditional']
                               +stats['regularization'], places=13)
        for direction in np.eye(4):
            delta = 1e-5*direction
            derivative = (objective(beta+delta)-objective(beta-delta))/2e-5
            self.assertAlmostEqual(derivative, 0., delta=1e-6)

    def test_ineligible_cells_permutations_and_scale(self):
        x, y, base, groups = sample()
        beta, stats = conditional.fit(x, y, base, groups)
        x[y < 0] = 1e100
        base[y < 0] = -1e100
        other, record = conditional.fit(x, y, base, groups)
        np.testing.assert_array_equal(other, beta)
        self.assertEqual(stats, record)
        x[y < 0] = 0.
        scaled = x*[1e-200, -2., 1., 1e180]
        other, record = conditional.fit(scaled[:, ::-1], y[:, ::-1], base[:, ::-1],
                                        groups[::-1, ::-1])
        np.testing.assert_allclose(scaled @ other, x @ beta, atol=1e-8)
        self.assertAlmostEqual(stats['objective'], record['objective'], places=12)

    def test_zero_design_and_no_informative_groups(self):
        x, y, base, groups = sample()
        beta, stats = conditional.fit(x*0., y, base, groups)
        self.assertTrue(stats['zero_design'])
        np.testing.assert_array_equal(base+x @ beta, base)
        self.assertAlmostEqual(stats['conditional'], enumerate_loss(base, y, groups))
        y[groups[0]] = y[groups[0, 0]]
        beta, stats = conditional.fit(x, y, base, groups)
        valid = y >= 0
        reference, audit = offset.fit(x[valid], y[valid], base[valid])
        self.assertEqual(stats['informative_groups'], 0)
        self.assertEqual(stats['conditional'], 0.)
        self.assertAlmostEqual(stats['objective'], audit['objective'], places=12)
        np.testing.assert_allclose(beta, reference, atol=1e-8)

    def test_bad_inputs_and_failed_optimization(self):
        x, y, base, groups = sample()
        for args in [(x.astype('f'), y, base, groups), (x, y*2, base, groups),
                     (x, y, base.astype('f'), groups), (x, y, base, groups[:1]),
                     (x, y, base, groups[[1, 1]]), (x, y, base, groups.astype(float)),
                     (x[:, :-1], y[:, :-1], base[:, :-1], groups),
                     (x, y*0, base, groups), (x, y, base*np.nan, groups)]:
            with self.assertRaises(ValueError):
                conditional.fit(*args)
        with patch.object(conditional, 'minimize') as solver:
            result = solver.return_value
            result.success = False
            result.message = 'iteration limit'
            with self.assertRaisesRegex(ValueError, 'iteration limit'):
                conditional.fit(x, y, base, groups)
            result.success = True
            result.x = np.full(3, 100.)
            with self.assertRaisesRegex(ValueError, 'stationarity'):
                conditional.fit(x, y, base, groups)


if __name__ == '__main__':
    unittest.main()
