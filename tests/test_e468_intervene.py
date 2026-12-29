import csv
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.E4_68A_relation import intervene as iv


class Intervention(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6801)
        self.x = rng.normal(size=(2, 9, 4, 2, 2, 8))
        self.geo = rng.normal(size=(2, 2, 9, 12))
        self.geo[1, ..., -2:] = self.geo[0, ..., -2:]
        self.proof = np.arange(9) == 2
        self.score = np.arange(9)

    def exchange(self):
        return iv.variants(self.x, self.geo, self.score, self.proof, self.proof)

    def test_layer_and_target(self):
        x = self.x.copy()
        arms, info = self.exchange()
        self.assertEqual((info['top'], info['top_hit'], info['target'], info['sole']), (8, 0, 2, 2))
        for k, v in enumerate(('B15', 'B33')):
            raw, geo = arms[v]
            np.testing.assert_array_equal(raw[..., k, :], x[::-1, ..., k, :])
            np.testing.assert_array_equal(raw[..., 1-k, :], x[..., 1-k, :])
            np.testing.assert_array_equal(geo, self.geo)
        np.testing.assert_array_equal(arms['top'][0][:, 8], x[::-1, 8])
        np.testing.assert_array_equal(arms['sole'][0][:, 2], x[::-1, 2])
        np.testing.assert_array_equal(self.x, x)

    def test_match(self):
        self.proof[5] = True
        arms, info = self.exchange()
        self.assertNotIn('sole', arms)
        self.assertEqual(info['target'], 5)
        self.assertFalse(self.proof[info['control']])
        for arm in ('equal_target', 'equal_control'):
            norms = np.linalg.norm((arms[arm][0]-self.x).reshape(2, -1), axis=1)
            np.testing.assert_allclose(norms, info['step'])
        self.x[1] = self.x[0]
        arms, info = self.exchange()
        self.assertNotIn('equal_control', arms)
        self.assertIsNone(info['step'])
        self.assertIn('H', arms)

    def test_motion_binding(self):
        self.geo[1, 0, 1, -1] += 1
        with self.assertRaises(ValueError):
            self.exchange()

    def test_endpoints_and_signs(self):
        arms, info = self.exchange()
        info['pair'] = 0
        z = np.broadcast_to(np.array([[-5., 2.], [-6., -1.]]), (len(arms), 2, 2)).copy()
        for name in ('H', 'both', 'equal_target'):
            z[list(arms).index(name)] = z[0, ::-1]
        report = iv.summarize(list(iv.paired_rows(info, arms, z)))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['arms']['H']['both_cross'], 1)
        self.assertEqual(report['arms']['equal_target']['add']['selective'], 1)
        self.assertEqual(report['arms']['geometry']['remove']['mean_logit'], 0.)
        z[1, 1, 0] += 1
        with self.assertRaises(AssertionError):
            list(iv.paired_rows(info, arms, z))

    def test_sibling_events(self):
        source = Path(__file__).resolve().parents[1]/'docs/goal/E4_67C26/interventions.csv'
        counts = [0, 0]
        with source.open() as f:
            for row in csv.DictReader(f):
                a, b, s = (int(row[k]) for k in ('block', 'clear_or_contact', 'side'))
                counts[int(a % 7 != 0)] += 1
                self.assertEqual(a//7, b//7)
                self.assertIn((a % 7, b % 7), ((0, s+1), (s+5, 0)))
        self.assertEqual(counts, [60, 36])
