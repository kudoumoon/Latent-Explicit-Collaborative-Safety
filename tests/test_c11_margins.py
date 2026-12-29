"""Synthetic C11-B1 checks against direct before/after loss enumeration."""
from itertools import combinations
import unittest

import numpy as np

from experiments.E4_67C11_value.margins import marginal


def sample():
    rng = np.random.default_rng(90454)
    y = rng.integers(-1, 2, (3, 34), dtype=np.int8)
    p = rng.random((3, 34))
    q = rng.random((8, 34))
    lengths = np.repeat([1., 2., 3., 4.], [6, 9, 12, 7])
    # Pairwise closeness need not be transitive.
    lengths[:3] = [1., 1. + 1.5e-9, 1. + 3e-9]
    y[:, :3] = 0
    return y, p, q, lengths


def explicit(y, p, q, lengths):
    rectangles = []
    for j in (1, 2):
        common = np.flatnonzero((y[0] >= 0) & (y[j] >= 0))
        for a, b in combinations(common, 2):
            if np.isclose(lengths[a], lengths[b], atol=1e-9, rtol=1e-9):
                rectangles.append((j, a, b))

    def losses(row):
        err = p.astype(np.float64) - y
        err[0] = row.astype(np.float64) - y[0]
        brier = np.mean(err[0, y[0] >= 0] ** 2)
        interaction = np.mean([
            (err[0, a] - err[j, a] - err[0, b] + err[j, b]) ** 2 / 4
            for j, a, b in rectangles
        ])
        return np.array([brier, interaction])

    return (losses(p[0]) - np.array([losses(row) for row in q])).T


class Margins(unittest.TestCase):
    def test_matches_enumeration_in_float64_without_mutation(self):
        y, p, q, lengths = sample()
        args = (y, p.astype(np.float32), q.astype(np.float32), lengths)
        for x in args:
            x.flags.writeable = False
        result = marginal(*args)
        for delta in result:
            self.assertEqual(delta.shape, (len(q),))
            self.assertEqual(delta.dtype, np.float64)
        np.testing.assert_allclose(result, explicit(*args), rtol=0, atol=1e-14)

    def test_pooled_rectangles_include_unchanged_targets(self):
        y = np.full((3, 34), -1)
        y[:, :3] = 0
        y[2, 2] = -1
        p = np.zeros_like(y, dtype=float)
        p[0, 2] = 1.
        q = np.zeros((1, 34))
        # Two nonzero contrasts among 3 + 1 rectangles, each scaled by 1/4.
        np.testing.assert_allclose(marginal(y, p, q, np.ones(34)), [[1/3], [1/8]])
        y[2, :] = -1
        np.testing.assert_allclose(marginal(y, p, q, np.ones(34)), [[1/3], [1/6]])

    def test_constant_shift_only_affects_absolute_loss(self):
        y = np.zeros((3, 34))
        p = np.full_like(y, .25)
        q = np.full((1, 34), .5)
        brier, interaction = marginal(y, p, q, np.ones(34))
        np.testing.assert_array_equal(brier, [-3/16])
        np.testing.assert_array_equal(interaction, [0.])

    def test_unchanged_and_ineligible_slots_have_zero_value(self):
        y, p, _, lengths = sample()
        q = np.tile(p[0], (2, 1))
        q[1, y[0] < 0] = 1. - q[1, y[0] < 0]
        np.testing.assert_array_equal(marginal(y, p, q, lengths), np.zeros((2, 2)))

    def test_action_peer_and_replacement_order(self):
        y, p, q, lengths = sample()
        expected = marginal(y, p, q, lengths)
        idx = np.random.default_rng(321).permutation(34)
        result = marginal(y[[0, 2, 1]][:, idx], p[[0, 2, 1]][:, idx],
                          q[::-1, idx], lengths[idx])
        np.testing.assert_allclose(result, np.asarray(expected)[:, ::-1],
                                   rtol=0, atol=1e-14)

    def test_empty_denominators_raise(self):
        y, p, q, lengths = sample()
        with self.assertRaisesRegex(ValueError, 'rectangles'):
            marginal(y, p, q, np.arange(34.))
        y[0] = -1
        with self.assertRaisesRegex(ValueError, 'Brier'):
            marginal(y, p, q, lengths)

    def test_reject_missing_malformed_or_unphysical_inputs(self):
        for i, value in enumerate([2., 1.01, -.1, -1.]):
            args = [x.astype(float) for x in sample()]
            with self.subTest(argument=i, kind='domain'), self.assertRaises(ValueError):
                args[i].flat[0] = value
                marginal(*args)
            with self.subTest(argument=i, kind='missing'), self.assertRaises(ValueError):
                args[i].flat[0] = np.nan
                marginal(*args)
            with self.subTest(argument=i, kind='shape'), self.assertRaises(ValueError):
                args[i] = args[i][:0]
                marginal(*args)
