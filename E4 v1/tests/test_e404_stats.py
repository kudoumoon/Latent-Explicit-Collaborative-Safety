"""Synthetic grid events only. No archived layouts or models are read."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_04_range import scoring as st


SEEDS = tuple(range(101, 113))


def fixture(right=.5):
    explicit, queries = [], {}
    for i, seed in enumerate(SEEDS):
        near = (.69, .72, .76, .79)[i % 4]
        boundary = 2 + i % 4
        for w in 'OLR':
            explicit.append(dict(seed=seed, world=w, meta=dict(near_x=near, far_y=.45)))
            for side in ('left', 'right'):
                matched = side[0].upper() == w
                for j, cm in enumerate(st.GRID):
                    def layers(multiplier):
                        result = {}
                        for k in st.TARGETS:
                            scale = {'27': .125, '33': .25}.get(k, .03125)
                            a = scale * (right if w == 'R' else 1)
                            d = (.5 + matched*a*multiplier) if w != 'O' else 0.
                            result[k] = dict(delta=d, na=2., nb=2., diff=d*2)
                        return result
                    queries[seed, w, side, cm] = dict(
                        delta=layers(j >= boundary),
                        adjacent=None if j == 0 else layers(.25*(j == boundary)))
    return queries, explicit


@patch.object(st, 'SEEDS', SEEDS)
class RangeTests(unittest.TestCase):
    def test_roundtrip_and_shift(self):
        result, curves, cases = st.summarize(*fixture())
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(curves), len(SEEDS)*7*7)
        self.assertTrue(all(row.keys() == curves[0].keys() for row in curves))
        self.assertTrue(all(row.keys() == cases[0].keys() for row in cases))
        self.assertTrue(result['aligned'])
        self.assertEqual(result['truth']['20']['j'], [2, 3, 4, 5]*3)
        for r in ('16', '20', '24'):
            info = result['truth'][r]
            self.assertEqual(sum(info['all'].values()), 504)
            self.assertEqual(info['penetration_flips_vs20'], 0 if r == '20' else 24)
            self.assertEqual(info['adjacent_penetration_flips'], 24)
        expected = (.125 + .25)/2 * .75
        main = result['H']['primary']['both']
        self.assertEqual(main['B']['ci95'], [expected, expected])
        self.assertEqual(main['trend']['mean'], expected)
        self.assertEqual(main['delta16']['mean'], 0)
        self.assertEqual(main['delta24']['mean'], 0)
        self.assertEqual(main['delta20']['mean'], expected)
        self.assertEqual(result['H_raw']['27']['L']['B']['mean'], .25)
        self.assertNotIn('primary', result['H_raw'])
        self.assertEqual(result['G']['primary']['both']['B']['mean'], expected/4)
        self.assertEqual(len(result['G']['primary']['both']['mean_curve']), 6)
        for row in cases:
            self.assertEqual(row['B'], row['delta20']-(row['delta16']+row['delta24'])/2)
        # Recompute one visual trajectory independently from the four projected extents.
        first = [r for r in curves if r['seed'] == SEEDS[0] and r['layer'] == '27']
        self.assertIsNone(first[0]['G_R'])
        self.assertEqual(first[2]['H_R'], .125/2)
        for row in first:
            spans = [max(0, .975-(.69-step*row['cm']/400)/.45) for step in (1, 2, 3, 4)]
            self.assertAlmostEqual(row['visual'], sum(spans)/(4*1.95))

    def test_bilateral_gate(self):
        result, _, _ = st.summarize(*fixture(right=-.5))
        b = result['H']['primary']['both']['B']
        self.assertGreater(b['ci95'][0], 0)
        self.assertLessEqual(b['tail'], .05)
        self.assertFalse(result['aligned'])

    def test_permutation_ties_and_pairing(self):
        intervals = np.array([[0., 2., 0., 0., 0., 0.], [0., 0., 3., 0., 0., 0.]])
        j = np.array([2, 3])
        draws = np.array([[0, 0], [1, 1]])
        _, report = st._local(intervals, j, draws, np.array([j, j[::-1], j]))
        self.assertEqual(report['mean'], 2.5)
        self.assertEqual(report['null_ge'], 2)
        self.assertEqual(report['tail'], .75)
        np.testing.assert_allclose(report['ci95'], [2.025, 2.975])

    def test_contact_and_input_errors(self):
        q, explicit = fixture()
        for row in explicit:
            row['meta']['near_x'] = .699 if row['seed'] % 2 else .701
        truth, j, _, points = st._truth(explicit)
        self.assertTrue(np.all(j == 3))
        self.assertEqual(truth['20']['same']['CONTACT'], 24)
        for i in range(len(SEEDS)):
            self.assertEqual(points[i, 2]['state20'], 'CONTACT')
        with self.assertRaisesRegex(ValueError, 'geometry panel'):
            st._truth(explicit[:-1] + [explicit[0]])
        q[SEEDS[0], 'R', 'right', 46]['adjacent'] = None
        with self.assertRaisesRegex(ValueError, 'adjacency'):
            st.summarize(q, explicit)
        q[SEEDS[0], 'L', 'left', 92] = {}
        with self.assertRaisesRegex(ValueError, 'query grid'):
            st.summarize(q, explicit)
