"""Standalone synthetic checks of C11-D1. No project observations or labels."""
from itertools import combinations
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from experiments.E4_67C11_value import risk_learn as risk


def sample():
    rng = np.random.default_rng(93)
    triads = rng.permutation(18).reshape(6, 3)
    fold = np.empty(18, dtype=np.int64)
    fold[triads] = np.array([0, 1, 2, 3, 4, 1])[:, None]
    lengths = np.tile([0., 1., 1., 1.+5e-10, 2., 2., 3.], (21, 1))
    y = rng.integers(0, 2, size=(18, 7), dtype=np.int8)
    y[:, 0] = -1
    y[triads[:4, 0], 3] = -1
    y[triads[1, 1], 4] = -1
    y[triads[0], 1:3] = 0  # Unchanged four-cell labels must still count.
    x = rng.normal(size=(21, 7, 5))
    x[..., 1] *= 10
    x[..., 2] += 12
    x[triads[2], :, 0] += 20  # A held-out fold must not enter the fit scale.
    return x, y, triads, lengths, fold


def explicit(x, y, triads, lengths, fold):
    pairs, data, targets, folds = 0, [], [], []
    for rows in triads:
        for i, j in combinations(rows, 2):
            valid = np.flatnonzero((y[i] >= 0) & (y[j] >= 0))
            pairs += len(valid)
            for a, b in combinations(valid, 2):
                if np.isclose(lengths[i, a], lengths[i, b], atol=1e-9, rtol=1e-9):
                    data.append(x[i, a]-x[j, a]-x[i, b]+x[j, b])
                    targets.append(y[i, a]-y[j, a]-y[i, b]+y[j, b])
                    folds.append(fold[i])
    return pairs, np.array(data), np.array(targets), np.array(folds)


def newton(x, y, penalty):
    """Small independent reference for the well-conditioned fixture."""
    x = np.column_stack((x, np.ones(len(y))))
    damping = np.eye(x.shape[1])*penalty
    damping[-1, -1] = 0.
    w = np.zeros(x.shape[1])
    for _ in range(12):
        p = expit(x @ w)
        hessian = x.T @ (x*(p*(1-p))[:, None])/len(y) + damping
        grad = x.T @ (p-y)/len(y) + damping @ w
        w -= np.linalg.solve(hessian, grad)
    return w[:-1], w[-1]


class RiskLearn(unittest.TestCase):
    def test_all_rectangles_match_direct_enumeration(self):
        args = sample()
        pairs, x, y, fold = explicit(*args)
        rect = risk._contrasts(*args)
        self.assertEqual(int(rect.pairs.sum()), pairs)
        np.testing.assert_array_equal(rect.rectangles, np.bincount(fold))
        for k in range(5):
            # Equality of the full augmented Gram implies equality of SSE
            # for arbitrary slopes, target variance, and all cross terms.
            raw = np.column_stack((x, y))[fold == k]
            compressed = np.column_stack((rect.x, rect.y))[rect.fold == k]
            np.testing.assert_allclose(compressed.T @ compressed, raw.T @ raw, atol=1e-10)

    def test_pooled_out_of_fold_losses_and_raw_refits(self):
        args = sample()
        models, audit = risk.fit(*args)
        json.dumps(audit, allow_nan=False)
        x, y, triads, lengths, fold = args
        pairs, dx, dy, owner = explicit(*args)
        self.assertEqual((audit['candidates'], audit['pairs'], audit['rectangles']),
                         ((y >= 0).sum(), pairs, len(dy)))
        r, a = np.nonzero(y >= 0)
        xx, yy, ff = x[r, a], y[r, a], fold[r]
        for name in ('absolute', 'relative'):
            loss = np.zeros(len(risk.LAMBDAS))
            for k, penalty in enumerate(risk.LAMBDAS):
                for held in range(6):  # 5 leaves all rows for the final fit.
                    train = xx[ff != held]
                    mean, std = train.mean(0), train.std(0)
                    if name == 'absolute':
                        w, b = newton((train-mean)/std, yy[ff != held], penalty)
                        beta = w/std
                        intercept = b-mean @ beta
                        signed = (xx[ff == held] @ beta+intercept)*(1-2*yy[ff == held])
                        total = np.logaddexp(0., signed).sum()
                    else:
                        z = dx[owner != held]/std
                        beta = np.linalg.solve(z.T @ z+penalty*len(z)*np.eye(z.shape[1]),
                                               z.T @ dy[owner != held])/std
                        intercept = 0.
                        total = ((dx[owner == held] @ beta-dy[owner == held])**2).sum()
                    if held < 5:
                        self.assertAlmostEqual(audit['folds'][held][name][k]['validation_sum'],
                                               total, delta=5e-5)
                        loss[k] += total
                    elif audit['selected'][name] == penalty:
                        np.testing.assert_allclose(models[name].beta, beta, atol=3e-6)
                        self.assertAlmostEqual(models[name].intercept, intercept, delta=1e-5)
            count = len(yy) if name == 'absolute' else len(dy)
            np.testing.assert_allclose(audit['pooled'][name], loss/count, atol=1e-6)
            self.assertEqual(audit['selected'][name], risk.LAMBDAS[np.argmin(loss)])

    def test_development_and_ineligible_values_cannot_change_fit(self):
        x, y, triads, lengths, fold = sample()
        models, audit = risk.fit(x, y, triads, lengths, fold)
        x[len(y):] = np.nan
        lengths[len(y):] = np.nan
        x[:len(y)][y < 0] = 1234.
        other, record = risk.fit(x, y, triads, lengths, fold)
        self.assertEqual(audit, record)
        for name, model in models.items():
            np.testing.assert_array_equal(model.beta, other[name].beta)
            self.assertEqual(model.intercept, other[name].intercept)

    def test_identical_arms_and_constant_columns(self):
        x, y, triads, lengths, fold = sample()
        x[triads] = x[triads[:, :1]]
        models, audit = risk.fit(x, y, triads, lengths, fold)
        self.assertGreater(audit['rectangles'], 0)
        self.assertTrue(audit['final']['relative'][0]['zero_design'])
        self.assertEqual(audit['selected']['relative'], max(risk.LAMBDAS))
        np.testing.assert_array_equal(models['relative'].beta, 0.)
        self.assertEqual(models['relative'].intercept, 0.)
        self.assertGreater(np.linalg.norm(models['absolute'].beta), 0.)
        x[:] = np.array([0., 1., 100., -5., .1])
        x[::2] += 2*np.finfo(float).eps
        models, audit = risk.fit(x, y, triads, lengths, fold)
        scale = audit['final']['scale']
        self.assertEqual(scale['frozen'], 5)
        self.assertGreater(scale['near_constant'], 0)
        self.assertEqual(scale['constant']+scale['near_constant'], 5)
        for name, model in models.items():
            self.assertEqual(audit['selected'][name], max(risk.LAMBDAS))
            np.testing.assert_array_equal(model.beta, 0.)
        self.assertAlmostEqual(expit(models['absolute'].intercept), y[y >= 0].mean())

    def test_scale_uses_only_fitting_fold_support(self):
        x, y, triads, lengths, fold = sample()
        x[:len(y), :, 1] = (fold[:, None] == 3)
        models, audit = risk.fit(x, y, triads, lengths, fold)
        for k, stats in enumerate(audit['folds']):
            self.assertEqual(stats['scale']['frozen_indices'], [1] if k == 3 else [])
        self.assertEqual(audit['final']['scale']['frozen'], 0)
        for name in models:
            info = audit['final'][name][0]
            self.assertLessEqual(info['grad_inf'], risk.GRAD_LIMIT[name])
            self.assertLess(info['max_export_error'], 1e-10)

    def test_invalid_inputs_fail(self):
        for kind in ('split', 'duplicate', 'unaligned', 'label', 'stop', 'nonfinite',
                     'ambiguous', 'missing_fold', 'one_class', 'no_rectangles'):
            x, y, triads, lengths, fold = sample()
            if kind == 'split':
                fold[triads[0, 1]] = 3
            elif kind == 'duplicate':
                triads[0, 1] = triads[0, 2]
            elif kind == 'unaligned':
                lengths[0, 1] = 4.
            elif kind == 'label':
                y[0, 1] = 2
            elif kind == 'stop':
                y[0, 0] = 0
            elif kind == 'nonfinite':
                x[0, 1, 2] = np.nan
            elif kind == 'ambiguous':
                lengths[:, 1:4] = [1., 1.+1.5e-9, 1.+3e-9]
            elif kind == 'missing_fold':
                fold[fold == 4] = 2
            elif kind == 'one_class':
                y[y == 1] = 0
            elif kind == 'no_rectangles':
                lengths[:] = np.arange(7)
            with self.subTest(kind), self.assertRaises(ValueError):
                risk.fit(x, y, triads, lengths, fold)

    def test_reject_solver_failure_and_false_success(self):
        with patch.object(risk, 'minimize') as solver:
            solver.return_value.success = False
            solver.return_value.message = 'iteration limit'
            with self.assertRaisesRegex(ValueError, 'iteration limit'):
                risk.fit(*sample())
            solver.return_value.success = True
            solver.return_value.x = np.ones(6)*100.
            with self.assertRaisesRegex(ValueError, 'stationarity'):
                risk.fit(*sample())


if __name__ == '__main__':
    unittest.main()
