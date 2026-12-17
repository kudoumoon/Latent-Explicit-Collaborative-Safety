"""Synthetic three-coordinate queries only. No model or archived responses."""
from itertools import product
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_07_paths import scoring as s


def distance(t):
    # OO = (1,0,0), candidate = (1,t,0).
    return 2 * abs(t) / (math.hypot(1, t) + 1)


def fixture(*, right=2., zero=False):
    records = {}
    for seed, wall, side in product(s.SEEDS, 'LR', ('left', 'right')):
        same = (side == 'left') == (wall == 'L')
        magnitude = (1. if wall == 'L' else right) if same else .25
        for cell in ('WW', 'WO', 'OW'):
            query = dict(delta={}, projection={})
            for layer in s.TARGETS:
                t = magnitude * (.5 if layer == '33' else 1.)
                donor = 0. if zero and layer == '27' else t
                y, z = {'WW': (donor, 0.), 'WO': (t/2, 0.), 'OW': (-t/4, t/2)}[cell]
                norm = math.hypot(y, z)
                query['delta'][layer] = dict(na=math.hypot(1., norm), nb=1.,
                                             diff=norm, delta=distance(norm))
                if cell != 'WW':
                    query['projection'][layer] = dict(
                        p=y/donor if donor else None, e=z/donor if donor else None,
                        donor_diff=donor, to_donor_diff=math.hypot(y-donor, z))
            records[seed, wall, cell, side] = query
    return records


@patch.object(s, 'SEEDS', (61, 62, 63, 64))
class ScoringTests(unittest.TestCase):
    def test_primary_side_sign_and_interaction(self):
        data = fixture()
        report, contrasts, projections = s.summarize(data)
        json.dumps([report, contrasts, projections], allow_nan=False)
        self.assertTrue(report['prope_necessity_refuted'])
        self.assertEqual(len(contrasts), 4 * 3 * (len(s.TARGETS) + 1))
        self.assertEqual(len(projections), 4 * 2 * 2 * 2 * len(s.TARGETS))
        primary = report['effects']['primary']
        for wall, t in [('L', 1.), ('R', 2.)]:
            expected = (distance(t/2)-distance(.125) + distance(t/4)-distance(.0625))/2
            self.assertAlmostEqual(primary[wall]['H_WO']['mean'], expected)
            np.testing.assert_allclose(primary[wall]['H_WO']['ci95'], [expected, expected])
        for row in contrasts:
            ww, wo, ow = (row['H_' + cell] for cell in ('WW', 'WO', 'OW'))
            self.assertAlmostEqual(row['N_P'], ww - wo)
            self.assertAlmostEqual(row['N_R'], ww - ow)
            self.assertAlmostEqual(row['interaction'], ww - wo - ow)
        projected = report['projection']['output']
        self.assertEqual(projected['OW']['mean_p'], -.25)
        self.assertEqual(projected['OW']['mean_e'], .5)
        self.assertEqual(projected['OW']['negative_p'], 16)
        self.assertEqual(projected['OW']['orthogonal_fraction'], 1.)
        self.assertEqual(projected['WO']['orthogonal_fraction'], 0.)

    def test_nonpositive_side_blocks_refutation(self):
        report, _, _ = s.summarize(fixture(right=.25))
        primary = report['effects']['primary']
        self.assertGreater(primary['both']['H_WO']['ci95'][0], 0)
        self.assertEqual(primary['R']['H_WO']['mean'], 0)
        self.assertFalse(report['prope_necessity_refuted'])

    def test_bootstrap_units_are_layouts(self):
        data = fixture()
        # Reversing both directions in a single layout gives opposite H_WO.
        for wall, cell in product('LR', s.CELLS):
            left, right = ((61, wall, cell, side) for side in s.SIDES)
            data[left], data[right] = data[right], data[left]
        report, _, _ = s.summarize(data)
        primary = report['effects']['primary']
        self.assertTrue(all(primary[w]['H_WO']['mean'] > 0 for w in 'LR'))
        self.assertLess(primary['both']['H_WO']['ci95'][0], 0)
        self.assertFalse(report['prope_necessity_refuted'])

    def test_zero_donor_keeps_layouts(self):
        report, _, rows = s.summarize(fixture(zero=True))
        stats = report['projection']['27']['WO']
        self.assertEqual(stats['undefined'], 16)
        self.assertIsNone(stats['orthogonal_fraction'])
        self.assertIsNone(stats['mean_p'])
        self.assertTrue(all(r['orthogonal_dominant'] is None for r in rows if r['layer'] == '27'))
        self.assertEqual(report['effects']['27']['both']['H_WW']['zero'], 4)
        self.assertEqual(report['effects']['27']['both']['H_WO']['positive'], 4)
        json.dumps(report, allow_nan=False)

    def test_incomplete_or_inconsistent_panel_rejected(self):
        data = fixture()
        key = (61, 'R', 'OW', 'left')
        data[key]['projection']['33']['e'] = .75
        with self.assertRaisesRegex(ValueError, 'projection norm'):
            s.summarize(data)
        del data[key]
        with self.assertRaisesRegex(ValueError, 'query panel'):
            s.summarize(data)
