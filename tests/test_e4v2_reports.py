"""Recalculate development summaries from public records, without torch or private assets."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.E4_28_read.interaction import audit
from experiments.E4_29_increment.run import arrange, describe
from wms.history_address import address


ROOT = Path(__file__).resolve().parents[1]/'docs/evidence/e4_v2'
A = ROOT/'E4_28_read/run_20261217_174121_243078'
B = ROOT/'E4_29_increment/run_20261217_173917_892474'


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


class DevelopmentRecords(unittest.TestCase):
    def test_manifest_and_addresses(self):
        for line in (ROOT/'public.sha256').read_text().splitlines():
            digest, key = line.split('  ')
            self.assertEqual(sha256((ROOT/key).read_bytes()).hexdigest(), digest)
        history = rows(ROOT/'E4_27_binding/run_20261217_173429_528736/addresses.jsonl')
        self.assertEqual(len(history), 48)
        q = [r for h in history for r in h['records']]
        self.assertEqual(Counter(r['decision'] for r in q), {'UNKNOWN': 7756, 'REJECT': 2132})
        tokens = address([r['source']['tick'] for r in q], [r['source']['pixel'] for r in q])
        np.testing.assert_equal(tokens, [r['token'] for r in q])
        self.assertTrue(all(r['missing'] > 0 for r in q))
        cases = rows(ROOT/'E4_27_binding/run_20261217_173818_056163/events.jsonl')
        self.assertEqual([r['case'] for r in cases], list(range(38)))
        self.assertTrue(all(r['action'] and r['risk_error'] < 1e-6 for r in cases))

    def test_reader_confusions(self):
        summary = json.loads((A/'summary.json').read_bytes())
        records = rows(A/'truth.jsonl')
        y = np.asarray([r['y'] for r in records]).reshape(12, 3, 2, 103)
        pred = rows(A/'predictions.jsonl')
        for arm, s in summary['models'].items():
            part = [r for r in pred if r['arm'] == arm]
            p = np.asarray([r['prob'] for r in part])
            self.assertEqual(int((p[:, 1, 0] > p[:, 1, 1]).sum() +
                                 (p[:, 2, 1] > p[:, 2, 0]).sum()), s['wins'])
            states = np.asarray([r['state'] for r in part])
            cm = np.bincount((3*y+states).ravel(), minlength=9).reshape(3, 3)
            np.testing.assert_equal(cm, s['confusion'])
            self.assertEqual(cm.trace(), s['correct'])
        changes = rows(A/'swaps.jsonl')
        self.assertEqual(len(changes), 48)
        for r in changes:
            self.assertEqual(r['p'][0], r['p'][4])
            self.assertEqual(r['p'][0], r['p'][5])
        result = audit(A/'predictions.jsonl')
        self.assertAlmostEqual(result['paired']['effect'],
                               json.loads((A/'interaction.json').read_bytes())['paired']['effect'])

    def test_terminal_pairs(self):
        y = arrange(rows(B/'labels.jsonl'))
        audit_stats, pairs, contrasts = describe(y)
        self.assertEqual(len(pairs), 96)
        self.assertEqual(len(contrasts), 96)
        target = json.loads((B/'summary.json').read_bytes())['audit']
        for key, value in audit_stats.items():
            np.testing.assert_allclose(value, target[key], rtol=1e-12)
        for records, filename, key in ((pairs, 'pairs', 'delta'), (contrasts, 'contrasts', 'dd')):
            np.testing.assert_allclose([r[key] for r in records],
                                       [r[key] for r in rows(B/(filename+'.jsonl'))])
