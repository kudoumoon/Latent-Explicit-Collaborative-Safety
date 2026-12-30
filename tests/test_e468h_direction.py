"""Synthetic H1 direction checks, without training archives, OOF data or model files."""
from dataclasses import replace
import json
import unittest

import numpy as np
import torch

from experiments.E4_68G_relations import shared_points as sp
from experiments.E4_68H_relations.direction import direction_loss, direction_stats, prepare_direction


def fixture():
    # The first history pair has two supported actions. The others have one each.
    # Block 7 contains both ambiguous and signed pixels. Block 13 is unobserved.
    gap = np.zeros((3, 34, 5))
    gap[0, 2] = [1., 1., 0., -1., 99.]
    gap[1, 4, 2] = -1.
    return sp.SharedPoints(2, np.array([7, 7, 7, 11, 13]), gap, gap,
                           np.arange(2, 34).reshape(16, 2), np.array([True]*4 + [False]))


class TestDirection(unittest.TestCase):
    def test_equal_weight_at_each_nonempty_level_and_g9_counts(self):
        p = fixture()
        t = prepare_direction(p, 1, 'cpu', torch.float64)
        d = np.zeros(sp.GRID)
        d[0, 2, [7, 11]] = d[1, 4, 7] = .2
        d[..., 13] = np.nan
        result = direction_stats(d, p)
        baseline = sp.point_stats(d, p)
        json.dumps(result, allow_nan=False)
        x = torch.tensor(d)
        losses = direction_loss(x, t)
        for name, loss, old_loss in zip(('delta', 'double'), losses, sp.point_loss(x, t.points)):
            r = result[name]
            self.assertEqual({k: r[k] for k in baseline[name]}, baseline[name])
            self.assertAlmostEqual(old_loss.item(), r['loss'])
            self.assertEqual((r['correct'], r['wrong'], r['ties']), (4, 4, 0))
            self.assertEqual((r['macro_correct'], r['macro_wrong'], r['macro_ties']), (.25, .75, 0.))
            self.assertAlmostEqual(loss.item(), np.logaddexp(0., -1.) + .75)
            self.assertAlmostEqual(loss.item(), r['sign_loss'], 14)
            grid = getattr(t, name)
            for key, expected in zip(('sign_n', 'sign_blocks', 'sign_actions', 'sign_histories'),
                                     (8, 6, 4, 3)):
                self.assertEqual(getattr(grid, key), expected)
                self.assertEqual(r[key], expected)
            self.assertAlmostEqual(grid.weight.sum().item(), 1.)
        np.testing.assert_allclose(t.double.weight[0, 0], [1/24, 1/24, 0., 1/12])
        np.testing.assert_allclose(t.double.weight[0, 1], [0., 0., 1/6, 0.])
        np.testing.assert_allclose(t.double.weight[2, 1], [0., 0., 1/3, 0.])

    def test_ties_have_gradient_and_double_cancels_additive_offsets(self):
        p = fixture()
        t = prepare_direction(p, 1, 'cpu', torch.float64)
        d = np.zeros(sp.GRID)
        r = direction_stats(d, p)['double']
        self.assertEqual((r['ties'], r['macro_ties'], r['correct'], r['wrong']), (8, 1., 0, 0))
        x = torch.tensor(d, requires_grad=True)
        single, double = direction_loss(x, t)
        self.assertAlmostEqual(double.item(), np.log(2.))
        double.backward()
        self.assertAlmostEqual(x.grad[0, 2, 7].item(), -.625)
        self.assertAlmostEqual(x.grad[0, 3, 7].item(), .625)
        self.assertAlmostEqual(x.grad[0, 2, 11].item(), .625)
        self.assertEqual(x.grad[..., 13].abs().sum().item(), 0.)
        shifted = x.detach() + torch.arange(3)[:, None, None] + torch.arange(34)[None, :, None]
        first, second = direction_loss(shifted, t)
        self.assertNotAlmostEqual(first.item(), single.item())
        self.assertAlmostEqual(second.item(), double.item())

    def test_endpoint_zero_excluded_separately_for_delta_and_double(self):
        p = fixture()
        lo, hi = np.zeros_like(p.lower), np.zeros_like(p.upper)
        # Pixel 2 is positive for delta, but its double interval starts at zero.
        lo[0, 2] = [0., -.25, .25, 1.e-50, 1.]
        hi[0, 2] = [.25, 0., .50, 2.e-50, 2.]
        hi[0, 3, 2] = .25
        p = replace(p, lower=lo, upper=hi)
        t = prepare_direction(p, 1, 'cpu')
        self.assertEqual(t.delta.sign[0, 2].tolist(), [0., 0., 1., 1.])
        self.assertEqual(t.double.sign[0, 0].tolist(), [0., 0., 0., 1.])
        self.assertEqual((t.delta.sign_n, t.double.sign_n), (4, 2))
        self.assertEqual((t.delta.sign_histories, t.double.sign_histories), (2, 2))
        exact = direction_stats(hi, p, pointwise=True)
        self.assertEqual((exact['delta']['correct'], exact['double']['correct']), (4, 2))
        self.assertEqual(exact['double']['macro_correct'], 1.)

    def test_random_asymmetric_intervals_and_finite_difference(self):
        rng = np.random.default_rng(681)
        p = fixture()
        lo = rng.normal(0., .1, p.lower.shape)
        p = replace(p, lower=lo, upper=lo + rng.uniform(0., .04, lo.shape))
        d = rng.uniform(.1, .5, sp.GRID)
        x = torch.tensor(d, requires_grad=True)
        truth = direction_stats(d, p)
        losses = direction_loss(x, prepare_direction(p, 1, 'cpu', torch.float64))
        fp32 = direction_loss(x.float(), prepare_direction(p, 1, 'cpu'))
        for name, loss, single_precision in zip(('delta', 'double'), losses, fp32):
            self.assertAlmostEqual(loss.item(), truth[name]['sign_loss'], 13)
            self.assertAlmostEqual(single_precision.item(), loss.item(), 6)
        sum(losses).backward()
        step = 1.e-5
        samples = []
        for sign in (-1, 1):
            trial = d.copy()
            trial[1, 2, 7] += sign * step
            r = direction_stats(trial, p)
            samples.append(r['delta']['sign_loss'] + r['double']['sign_loss'])
        self.assertAlmostEqual(x.grad[1, 2, 7].item(), (samples[1] - samples[0]) / (2*step), 9)

    def test_empty_denominators_are_neither_success_nor_zero_loss(self):
        p = fixture()
        gap = np.zeros_like(p.lower)
        gap[0] = 1.
        flat = replace(p, lower=gap, upper=gap)
        missing = replace(p, covered=np.zeros(5, bool))
        for target, name in ((flat, 'double'), (missing, 'delta')):
            r = direction_stats(np.zeros(sp.GRID), target)[name]
            json.dumps(r, allow_nan=False)
            self.assertEqual((r['sign_n'], r['sign_actions'], r['sign_histories']), (0, 0, 0))
            for key in ('sign_loss', 'macro_correct', 'macro_wrong', 'macro_ties'):
                self.assertIsNone(r[key])
            with self.assertRaisesRegex(ValueError, f'no covered {name} direction'):
                prepare_direction(target, 1, 'cpu')

    def test_fold_restriction_scorer_fields_and_bad_distances(self):
        p = fixture()
        for fold in (2, 4, -1, True):
            with self.assertRaises(ValueError):
                prepare_direction(p, fold, 'cpu')
        for meta in (dict(pixel_depth=np.ones((5, 3))), dict(center_active=np.ones((3, 5), bool))):
            with self.assertRaisesRegex(ValueError, 'scorer-only'):
                prepare_direction(replace(p, **meta), 1, 'cpu')
        with self.assertRaisesRegex(ValueError, 'prepared training'):
            direction_loss(torch.zeros(sp.GRID), p)
        t = prepare_direction(p, 1, 'cpu')
        x = torch.zeros(sp.GRID)
        with self.assertRaisesRegex(ValueError, 'grid or precision'):
            direction_loss(x.double(), t)
        x[1, 3, 7] = torch.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            direction_loss(x, t)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            direction_stats(x.numpy(), p)


if __name__ == '__main__':
    unittest.main()
