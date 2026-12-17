"""Synthetic vectors only. No HY or research inputs are loaded."""
from itertools import product
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_10_temporal import scoring as s


def fixture(*, zero=None, reverse_b=False, neutral_right=False):
    # O=(1,0,0), W=(1,t,0). K points backwards, Z is purely orthogonal.
    data = {}
    for seed, wall, side, cell in product(s.SEEDS, 'LR', s.SIDES, 'WKZB'):
        same = (wall == 'L') == (side == 'left')
        q = dict(delta={}, projection=None if cell == 'W' else {})
        for layer in s.TARGETS:
            t = (2. if same else .5) * (.5 if layer == '33' else 1.)
            if wall == 'R':
                t *= .5
            u = 0. if zero == (seed, wall, side, layer) else t
            b = -t/2 if reverse_b else t/2
            if neutral_right and wall == 'R':
                b = 0.
            y, z = {'W': (u, 0.), 'K': (-t, 0.), 'Z': (0., t), 'B': (b, t)}[cell]
            d, a = math.hypot(y, z), math.hypot(1., y, z)
            q['delta'][layer] = dict(delta=2*d/(a+1), na=a, nb=1., diff=d)
            if cell != 'W':
                q['projection'][layer] = dict(dot=y*u, donor_diff=u,
                                              to_donor_diff=math.hypot(y-u, z),
                                              p=y/u if u else None, e=z/u if u else None)
        data[seed, wall, cell, side] = q
    return data


@patch.object(s, 'SEEDS', (71, 72, 73, 74))
class TemporalTests(unittest.TestCase):
    def test_direction_uses_natural_norm_and_both_walls(self):
        summary, rows, projections = s.summarize(fixture())
        json.dumps([summary, rows, projections], allow_nan=False)
        self.assertEqual(len(rows), 4 * 3 * (len(s.TARGETS) + 1))
        self.assertEqual(len(projections), 4 * 4 * 3 * len(s.TARGETS))
        self.assertTrue(summary['last_position_necessity_refuted'])

        def natural(t):
            return 2*t/(math.sqrt(1 + t*t) + 1)

        primary = summary['effects']['primary']
        expected = []
        for wall, amplitude in [('L', 2.), ('R', 1.)]:
            effect = np.mean([natural(t)-natural(t/4) for t in (amplitude, amplitude/2)])
            expected.append(effect/2)
            for cell, multiplier in [('W', 1.), ('K', -1.), ('Z', 0.), ('B', .5)]:
                self.assertAlmostEqual(primary[wall]['H_' + cell]['mean'], effect * multiplier)
            self.assertGreater(primary[wall]['D_Z']['mean'], 0.)
        np.testing.assert_allclose(primary['both']['H_B']['ci95'], [np.mean(expected)] * 2)
        self.assertEqual(summary['projection']['output']['K']['negative_p'], 16)
        self.assertEqual(summary['projection']['27']['B']['orthogonal_fraction'], 1.)
        self.assertEqual(summary['projection']['27']['K']['orthogonal_fraction'], 0.)

    def test_wrong_direction_or_neutral_side_cannot_pass(self):
        report, _, _ = s.summarize(fixture(reverse_b=True))
        self.assertGreater(report['effects']['primary']['both']['D_B']['mean'], 0.)
        self.assertFalse(report['last_position_necessity_refuted'])
        report, _, _ = s.summarize(fixture(neutral_right=True))
        self.assertGreater(report['effects']['primary']['both']['H_B']['ci95'][0], 0.)
        self.assertFalse(report['last_position_necessity_refuted'])

    def test_one_layout_reversed_preserves_pairing(self):
        panel = fixture()
        for wall, cell in product('LR', 'WKZB'):
            a, b = ((71, wall, cell, side) for side in s.SIDES)
            panel[a], panel[b] = panel[b], panel[a]
        result, _, _ = s.summarize(panel)
        primary = result['effects']['primary']
        self.assertTrue(all(primary[w]['H_B']['mean'] > 0 for w in 'LR'))
        self.assertLess(primary['both']['H_B']['ci95'][0], 0.)
        self.assertFalse(result['last_position_necessity_refuted'])

    def test_zero_natural_direction_invalidates_whole_statistic_only_where_used(self):
        result, rows, projections = s.summarize(fixture(zero=(72, 'L', 'right', '27')))
        json.dumps([result, rows, projections], allow_nan=False)
        self.assertFalse(result['last_position_necessity_refuted'])
        self.assertEqual(result['projection']['27']['B']['undefined'], 1)
        self.assertIsNone(result['projection']['27']['B']['mean_p'])
        self.assertIsNone(result['projection']['27']['B']['orthogonal_fraction'])
        for layer in ('27', 'primary'):
            both = result['effects'][layer]['both']
            self.assertIsNone(both['H_B']['mean'])
            self.assertIsNone(both['H_B']['ci95'])
            self.assertEqual(both['H_B']['undefined_layouts'], 1)
            self.assertIsNotNone(both['D_B']['mean'])
            self.assertIsNotNone(result['effects'][layer]['R']['H_B']['mean'])
        self.assertIsNotNone(result['effects']['33']['both']['H_B']['mean'])
        unaffected, _, _ = s.summarize(fixture(zero=(72, 'L', 'right', 'output')))
        self.assertTrue(unaffected['last_position_necessity_refuted'])

    def test_corruption_rejected(self):
        data = fixture()
        key = (71, 'L', 'Z', 'right')
        data[key]['projection']['33']['dot'] = 1.
        with self.assertRaisesRegex(ValueError, 'dot projection'):
            s.summarize(data)
        del data[key]
        with self.assertRaisesRegex(ValueError, 'query panel'):
            s.summarize(data)
