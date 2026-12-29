"""Regression of published C26 risk pairs and synthetic site/response fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_68A_relation import contrast as c


def fixture():
    # Only the label and prior risk are archival. All evidence and posteriors below
    # are artificial test inputs, never a reconstruction of the C26 response bank.
    root = Path(__file__).resolve().parents[1]
    truth = np.full(c.SHAPE, '', dtype='<U11')
    p = np.full(c.SHAPE, np.nan)
    with (root/'docs/goal/E4_67C26/requests.csv').open() as f:
        for row in csv.DictReader(f):
            if row['mode'] == 'self':
                key = int(row['history']), int(row['side']), c.METRES.index(float(row['length']))
                truth[key], p[key] = row['truth'], float(row['p'])
    counts = np.zeros((*c.SHAPE, 9), np.int32)
    counts[..., 1] = truth == 'PENETRATION'
    ids = np.broadcast_to(np.arange(18).reshape(2, 9), (168, 2, 9)).copy()
    site = np.zeros_like(counts, dtype=float)
    site[..., 1] = 1.
    return dict(risk=p, site=site, post_risk=p.copy(), post_site=site.copy()), ids, counts, truth


class Contrasts(unittest.TestCase):
    def test_c26_rank_and_csv(self):
        row, ids, counts, truth = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            report, pins = c.run(out, {'example': row}, ids, counts, truth.reshape(168, 6))
            json.dumps(report, allow_nan=False)
            result = report['models']['example']
            self.assertEqual(result['quality']['prior']['miss'], 6)
            self.assertEqual(result['quality']['prior']['located_unalerted'], 6)
            self.assertEqual(result['side']['prior']['win'], 132)
            self.assertEqual(result['event']['prior']['win'], 95)
            self.assertEqual(result['event']['prior']['loss'], 1)
            self.assertEqual(result['event']['prior']['joint'], 95)
            self.assertEqual(result['event']['prior']['controls'], 96)
            for key, n in [('contrast_pairs.csv', 228), ('contrast_actions.csv', 1008)]:
                self.assertEqual(pins[key], hashlib.sha256((out/key).read_bytes()).hexdigest())
                with (out/key).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)
            with self.assertRaises(FileExistsError):
                c.run(out, {'example': row}, ids, counts, truth)

    def test_hit_excludes_posterior_and_paired_static(self):
        row, ids, counts, truth = fixture()
        counts[..., 4] = counts[..., 1]
        hit = counts[..., 4] > 0
        row['post_risk'][hit] = np.nan
        row['post_site'][hit] = np.nan
        views = c.predictions(row, ids, counts)
        pairs = c.pairs(hit)['event']
        data = list(c.pair_rows('example', 'event', pairs, views, truth))
        self.assertEqual(c.summarize(data)['post']['n'], 0)
        self.assertTrue(all(r['static_delta'] is None and r['post_joint'] is None for r in data))
        self.assertEqual(c.quality(views['post'], truth)['n'], 612)
        row['post_risk'][0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            c.predictions(row, ids, counts)

    def test_opposite_control_ties_and_paired_changes(self):
        row, ids, counts, truth = fixture()
        keys = c.pairs(truth == 'PENETRATION')['event'][:3]
        row['risk'].fill(.5)
        row['post_risk'].fill(.5)
        row['site'][..., 4] = 9.
        row['post_site'][..., 4] = 99.
        for i, (a, b) in enumerate(keys):
            row['risk'][a] = (.75, .75, .5)[i]
            row['risk'][c.opposite(b)] = (.25, .5, .5)[i]
            row['post_risk'][a] = (.25, .75, .75)[i]
        row['post_site'][keys[1][0]][2] = 10.
        views = c.predictions(row, ids, counts)
        data = list(c.pair_rows('example', 'event', keys, views, truth))
        summary = c.summarize(data)
        self.assertEqual(summary['prior']['tie'], 1)
        self.assertEqual(summary['prior']['selective'], 1)
        self.assertEqual(summary['prior']['joint'], 0)
        self.assertEqual(summary['static']['joint'], 2)
        self.assertEqual(summary['post']['joint'], 1)
        self.assertEqual(summary['changes']['joint'], {'gain': 1, 'loss': 2})
        self.assertEqual(summary['changes']['rank'], {'gain': 1, 'loss': 1})

    def test_reference_corruption_fails(self):
        _, ids, counts, truth = fixture()
        ids[0, 0, 0] = 99
        with self.assertRaises(ValueError):
            c.validate(ids, counts, truth)
        ids[0] = ids[1]
        counts[0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            c.validate(ids, counts, truth)


if __name__ == '__main__':
    unittest.main()
