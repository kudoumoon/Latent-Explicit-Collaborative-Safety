import csv
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.E4_68A_relation import decision_swap as sw


class DecisionSwap(unittest.TestCase):
    def test_exact_budget_and_tie(self):
        score = np.array([[.8, .2], [.6, .2], [.6, .3], [.2, .5]])
        hit = np.array([True, False, True, False])
        orig = score.copy()
        before = sw.masks(score, 4, (2,))
        self.assertEqual(before['risk_2'].tolist(), [True, True, False, False])
        value = sw.change(score, 0, [.1, .2], before, hit, 4, (2,))
        self.assertEqual(value['queues']['risk_2']['entered'], [2])
        self.assertEqual(value['queues']['risk_2']['left'], [0])
        self.assertEqual(value['queues']['risk_2']['fixed'], 1)
        self.assertEqual(value['queues']['union']['delta'], -1)
        self.assertEqual(value['queues']['union_4']['delta'], 0)
        np.testing.assert_array_equal(score, orig)

    def test_strict_cost_and_gate(self):
        scores = np.array([[.8, .2], [.2, .5], [.1, .1]])
        before = sw.masks(scores, 2, (1,))
        updated = sw.change(scores, 0, [.3, .8], before, np.array([True, False, False]), 2, (1,))
        self.assertEqual(updated['queues']['q_1']['delta'], 1)
        self.assertEqual(updated['queues']['risk']['delta'], -1)
        self.assertEqual(updated['queues']['union']['fixed'], 1)
        with self.assertRaises(ValueError):
            sw.masks(scores, 4, (1,))

    def test_eight_recipient_audit(self):
        # The V3 decisions and labels are public. Every model input and witness is synthetic.
        torch.set_num_threads(1)
        torch.manual_seed(68)
        shape = sw.contrast.SHAPE
        truth = np.full(shape, '', dtype='<U11')
        base = np.full(shape, '', dtype='<U6')
        path = Path(__file__).resolve().parents[1]/'docs/goal/E4_67C26/requests.csv'
        with path.open() as f:
            for row in csv.DictReader(f):
                if row['mode'] == 'self':
                    idx = int(row['history']), int(row['side']), sw.contrast.METRES.index(float(row['length']))
                    truth[idx], base[idx] = row['truth'], row['initial']
        counts = np.zeros((*shape, 9), np.int32)
        counts[..., 1] = truth == 'PENETRATION'
        raw = torch.randn(336, 9, 4, 2, 2, 5).bfloat16()
        geom = torch.randn(336, 3, 9, 12, dtype=torch.double)
        geom[..., -2:] = geom[torch.arange(336)//14*14+torch.arange(336)%2, ..., -2:]
        stats = sw.train.stats(raw.double(), geom)
        model = sw.train.net.Reader('both', 5).double().eval()
        reader = SimpleNamespace(raw=raw, geom=geom, models=[(model, stats)]*6,
                                 ids=np.broadcast_to(np.arange(18).reshape(2, 9), (168, 2, 9)),
                                 bank={'counts': counts}, base=base)
        pred = sw.train.forecast(model, *sw.train.normalize(raw.double(), geom, stats))
        decoded = sw.evaluate.decode({k: v.numpy() for k, v in pred.items()}, np.zeros(shape, bool))
        report = sw.audit(reader, decoded, truth)
        json.dumps(report, allow_nan=False)
        self.assertEqual([report['groups'][k]['n'] for k in ('remove', 'move')], [4, 4])
        self.assertEqual(len(report['catalog']), 640)
        for case in report['cases']:
            target = case['index']
            entry = report['catalog'][target]
            self.assertEqual(case['tile'], entry['tile'])
            for arm in sw.ARMS:
                for policy in ('q_28', 'risk_326'):
                    changed = case['arms'][arm]['queues'][policy]
                    self.assertEqual(changed['paid'], report['baseline'][policy]['paid'])
                    if changed['left']:
                        self.assertIn(target, changed['left']+changed['entered'])
