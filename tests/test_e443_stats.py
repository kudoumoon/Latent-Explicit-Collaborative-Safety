from itertools import product
import json
import unittest

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES
from experiments.E4_43_spatial_template.metrics import EPS, TERMS
from experiments.E4_43_spatial_template.stats import (
    FACTORS, FIRST_DRAW, attach_cross, estimates, evaluate, ordered, ranks, rematch, weights,
)


def synthetic_rows(stage):
    rows = []
    model = stage == 'model'
    for i, seed in enumerate(SEEDS):
        for side, other, n in product(SIDES, (0, 1), (0, 1) if model else (None,)):
            terms, projection, numerator = {}, {}, {}
            factor = dict(d=1., d0=.95, d1=1.05, v0=-.45, v1=-.35, v=-.4,
                          natural=.6, interaction=.1, current=0., roundtrip=2.)
            for effect in FACTORS if model else [stage]:
                val = factor[effect] * (i + 1)
                terms[effect] = dict.fromkeys(TERMS, val)
                numerator[effect] = dict.fromkeys(TERMS, val * (i + 1) * 3)
                if effect in ('d', 'v', 'natural', 'roundtrip', 'current'):
                    # Requested target j gives the source's diagonal only. Unequal target N.
                    projection[effect] = [val * (j + 1) * 3 if i == j else 0.
                                          for j in range(len(SEEDS))]
            rows.append(dict(seed=seed, side=side, opposite=other, n=n, stage=stage,
                             N=(i + 1) * 3, terms=terms, numerator=numerator,
                             projection=projection, p=[0, 0]))
    return rows


class ResamplingTests(unittest.TestCase):
    def test_duplicate_draws_recompute_signs_and_exclude_all_copies(self):
        rng = np.random.default_rng(15)
        a = rng.normal(size=(4, 4, 3))
        w = np.array([[2, 0, 1, 1], [0, 3, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]])
        got = rematch(a, w)
        expected = np.empty_like(got)
        for b, sample in enumerate(w):
            for i in range(4):
                chosen = [j for j in np.repeat(np.arange(4), sample) if j != i]
                expected[b, i] = a[i, i] - a[i, chosen].mean(axis=0)
        np.testing.assert_allclose(got, expected)
        values = estimates(got, w, EPS)
        for k in range(len(w)):
            repeated = np.repeat(expected[k], w[k], axis=0)
            np.testing.assert_allclose(values[k], [repeated.mean(), abs(repeated).mean(),
                                                   ranks(repeated, EPS).mean()])
        self.assertFalse(np.allclose(values[:, 2], estimates(got[2], w, EPS)[:, 2]))
        with self.assertRaises(ValueError):
            rematch(a, np.array([[0, 0, 4, 0]]))

    def test_layout_weight_and_legacy_tie_convention(self):
        counts = weights()
        self.assertEqual(counts.shape, (10000 + FIRST_DRAW, 12))
        np.testing.assert_array_equal(counts[1:13], 1 - np.eye(12, dtype=int))
        np.testing.assert_array_equal(counts[FIRST_DRAW:].sum(1), 12)
        tiny = np.array([-1e-14, 0., 1e-14])
        np.testing.assert_array_equal(ranks(tiny, 0.), [0., .5, 1.])
        np.testing.assert_array_equal(ranks(tiny, EPS), [.5, .5, .5])

    def test_shared_arbitrary_style_has_zero_advantage(self):
        style = np.random.default_rng(22).normal(size=(12, 1, 8))
        a = np.repeat(style, 12, axis=1)
        np.testing.assert_allclose(rematch(a, weights()[:30]), 0., atol=EPS)

    def test_missing_pair_or_diagonal_drift_stops(self):
        rows = synthetic_rows('roundtrip')
        with self.assertRaises(ValueError):
            ordered(rows[:-1] + rows[:1], 'roundtrip')
        rows[1]['projection']['roundtrip'][0] += 1.
        with self.assertRaises(ValueError):
            attach_cross(rows, ['roundtrip'])

    def test_decision_uses_layout_paired_control_and_full_counts(self):
        groups = synthetic_rows('model')
        controls = synthetic_rows('roundtrip') + synthetic_rows('current')
        decision, stats, cross = evaluate(groups, controls, 1.)
        self.assertTrue(decision['investigate'])
        self.assertTrue(decision['calibrated'])
        self.assertEqual(len(cross), 384)
        for term, gate in decision['gates'].items():
            self.assertAlmostEqual(gate['d_minus_001_rt'][0], .98 * 6.5)
            self.assertAlmostEqual(gate['without_41510'], .98 * (78 - 10) / 11)
        for s in stats:
            self.assertEqual(len(s['leave_one']), 12)
            self.assertEqual(len(s['layouts']), 12)
            self.assertEqual(s['n'], 96 if s['effect'] in FACTORS else 48)
            self.assertEqual(s['n'], s['wins'] + s['losses'] + s['ties'])
        json.dumps([decision, stats, cross, groups, controls], allow_nan=False)

    def test_failed_calibration_is_undefined_and_zero_static_enforced(self):
        controls = synthetic_rows('roundtrip') + synthetic_rows('current')
        decision, _, _ = evaluate(synthetic_rows('model'), controls, .89)
        self.assertIsNone(decision['investigate'])
        self.assertFalse(decision['calibrated'])
        controls = synthetic_rows('roundtrip') + synthetic_rows('current')
        controls[-1]['terms']['current']['p'] = 1e-14
        with self.assertRaises(ValueError):
            evaluate(synthetic_rows('model'), controls, 1.)
