"""Synthetic controls only. No project files or private assets are consumed."""
import unittest

import numpy as np

from experiments.E4_29_increment.run import SEEDS
from experiments.E4_34_prefix.score import estimate
from experiments.E4_44_codec_null.common import GROUPS
from experiments.E4_44_codec_null.stats import decision, group, summarize


def example(key, d, v, old_d):
    reference = {}
    for n, shift in enumerate((-1., 1.)):
        old = np.array([[0., old_d+shift], [0., old_d+shift]])
        reference[(*key, n)] = dict(matrix=old.tolist(), **estimate(old))
    matrix = np.array([[-1., -1.+d], [-1.+v, -1.+d+v]])
    return group(key, matrix, [-1., 1.], reference, .25)


class StatisticalTests(unittest.TestCase):
    def test_directions_can_pass_without_scale(self):
        rows = [example(k, 1., -1., 10.) for k in GROUPS]
        stats = summarize(rows)
        self.assertTrue(stats['decision']['same_pattern'])
        self.assertFalse(stats['decision']['same_pattern_at_reference_scale'])
        self.assertEqual(stats['estimates']['d_margin'], [0.]*3)
        self.assertEqual(stats['joint_count'], 48)
        self.assertEqual(stats['cells']['01']['ties'], 48)
        self.assertEqual(stats['estimates']['p01_wall'], [0.]*3)
        self.assertEqual(stats['estimates']['p01_accuracy'], [.5]*3)
        self.assertEqual(stats['signs']['natural']['ties'], 48)
        self.assertEqual(stats['signs']['v']['negative'], 48)
        self.assertEqual(stats['estimates']['negative_v_rank'], [1.]*3)
        self.assertEqual(stats['estimates']['v_rank'], [0.]*3)

    def test_layouts_paired_including_41510(self):
        rows = []
        for key in GROUPS:
            d = 10. if key[0] == 41510 else 0.
            rows.append(example(key, d, -d, 10.*(d-1)))
        stats = summarize(rows)
        draws = np.random.default_rng(444).integers(12, size=(10000, 12))
        per_layout = np.array([10. if s == 41510 else 0. for s in SEEDS])
        expected = np.percentile(per_layout[draws].mean(1), [2.5, 97.5])
        np.testing.assert_array_equal(stats['estimates']['d'][1:], expected)
        self.assertEqual(stats['estimates']['d_margin'], [1.]*3)
        self.assertEqual(stats['joint_count'], 4)
        self.assertEqual(stats['influence_41510']['d']['without'], 0.)
        self.assertEqual(stats['influence_41510']['d']['signed_share'], 1.)
        self.assertEqual([r['omitted'] for r in stats['leave_one_out']], list(SEEDS))
        self.assertFalse(stats['decision']['d_direction'])
        self.assertAlmostEqual(stats['estimates']['d_rank'][0], 26/48)
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+[rows[0]])

    def test_strict_thresholds(self):
        stats = {k: [1., 1., 1.] for k in
                 ('roundtrip_accuracy', 'roundtrip_rank', 'd_rank', 'd0_rank', 'd1_rank',
                  'negative_v_rank', 'negative_v0_rank', 'negative_v1_rank', 'd_abs', 'd_margin')}
        stats.update(d_rank=[.6, .51, .7], natural_abs=[.499, 0., 1.])
        self.assertTrue(decision(stats)['same_pattern_at_reference_scale'])
        for key, value in [('negative_v0_rank', [.5]), ('negative_v_rank', [.7, .5]),
                           ('d1_rank', [.5]), ('natural_abs', [.5])]:
            self.assertFalse(decision(dict(stats, **{key: value}))['same_pattern'])
        for key in ('roundtrip_accuracy', 'roundtrip_rank'):
            self.assertIsNone(decision(dict(stats, **{key: [.89]}))['same_pattern'])

    def test_effects_require_matching_control_and_legacy_noise(self):
        matrix = np.array([[0., 1.], [-1., 0.]])
        key = GROUPS[0]
        legacy = {(*key, n): dict(matrix=matrix.tolist(), **estimate(matrix)) for n in (0, 1)}
        with self.assertRaises(ValueError):
            group(key, matrix, [-1., 1.], legacy, 0.)
        legacy[(*key, 1)]['d'] += .1
        with self.assertRaises(ValueError):
            group(key, matrix, [0., 1.], legacy, 0.)
