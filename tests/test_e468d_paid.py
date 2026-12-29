"""Synthetic C5-shaped queues. No panels, trained weights or held-out data."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_68D_update import paid as p


def logits(site, other):
    result = {}
    for state, proposal in (('neutral', site), ('refute', other)):
        x = np.zeros((336, 3, 10))
        s = np.zeros((*x.shape, 9))
        s[:, :, 0, 1] = 3.
        s[:, :, 0, 2] = 2.
        s[:, :, 1:, proposal] = 5. if state == 'neutral' else 6.
        result[state+'_event'] = x
        result[state+'_source'] = s
        result[state+'_q'] = s-1.
    return result


class TestPaid(unittest.TestCase):
    def setUp(self):
        self.shape = p.d.SHAPE
        self.ids = np.broadcast_to(np.arange(18).reshape(2, 9), (168, 2, 9))
        self.base = np.full(self.shape, 'REJECT', dtype='<U7')
        self.base[[0, 28], 0] = 'PASS'
        self.bank = dict(ids=self.ids, counts=np.zeros((*self.shape, 9), dtype=int),
                         refuted=np.zeros((*self.shape, 9), dtype=bool))
        self.row = dict(p.d.prior(logits(2, 3)), paid=logits(5, 6))
        self.panel = dict(base=self.base, ids=self.ids, low=np.zeros((168, 2, 9, 3)),
                          gap=np.zeros((168, 2, 9, 3)), RGB=np.zeros_like(self.ids))

    def first(self):
        return p.d.r.pay(self.base == 'PASS', np.full(self.shape, 4), self.bank)

    def test_bayes_avoids_saturation(self):
        pred = self.row['pred']
        pred['neutral_event'][0, :, 0] = [900., 800., 700.]
        pred['neutral_q'][0, :, 0, 4] = [901., 899., 902.]
        z = p.bayes_logit(pred, 4)
        np.testing.assert_allclose(z[0, 0], [-1., 1., -2.])
        prior = self.row['risk'][28, 0]
        q = self.row['q'][28, 0, :, 4]
        np.testing.assert_allclose(expit(z[28, 0]), prior*(1-q)/(1-prior*q))

    def test_reply_ablation_and_prefix_isolation(self):
        self.bank['refuted'][0, 0, 1, 4] = True
        self.bank['counts'][28, 0, 2, 4] = 10
        first = self.first()
        low = self.panel['low'].swapaxes(-1, -2)
        plans, bits = p.queues(first, 4, self.row, self.bank, low)
        self.assertEqual(bits[0, 0].tolist(), [0, 2, 2])
        self.assertEqual(bits[28, 0, 2], -1)
        self.assertEqual([plans[k][0][0, 0, 0] for k in ('prior','empty','flags','post')], [1,2,2,5])
        self.assertEqual([plans[k][0][0, 0, 1] for k in ('prior','empty','flags','post')], [1,2,3,6])
        self.bank['refuted'][0, 0, 0, 8] = True
        for key in self.row['paid']:
            self.row['paid'][key][:, :, 9] = 1000.
        again, _ = p.queues(first, 4, self.row, self.bank, low)
        for loc, (site, ranks) in plans.items():
            np.testing.assert_array_equal(site, again[loc][0])
            for key, order in ranks.items():
                np.testing.assert_array_equal(order, again[loc][1][key])
                self.assertTrue((order[first[1] != 0] == 0).all())
        # Check the score itself. A later request can compete in the same queue,
        # but its measurement must not change any shorter request's prediction.
        self.row['paid']['refute_source'][0, 2, 5, 0] = 2000.
        self.bank['refuted'][0, 0, 2, 4] = True
        after = p.updates(self.row, self.first(), self.bank)[2]
        self.assertEqual(after['peak'][0, 0, :, 0].tolist(), [0., 0., 2000.])
        self.assertEqual(after['site'][0, 0].argmax(-1).tolist(), [5, 6, 0])
        self.row['risk'][0, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'masked reply'):
            p.updates(self.row, self.first(), self.bank)

    def test_full_ledger_costs_and_legal_rejection(self):
        truth = np.full(self.shape, 'FREE', dtype='<U11')
        truth[0, 0, 1:] = 'PENETRATION'
        self.bank['counts'][0, 0, 1:, 1] = 7
        self.bank['counts'][0, 0, 2, 5] = 9
        self.bank['counts'][28, 0, 1, 5] = 1  # Deliberate CONTACT error must remain visible.
        truth[28, 0, 1] = 'CONTACT'
        with TemporaryDirectory() as folder:
            out = Path(folder)
            models = dict(measured=self.row, binary=p.d.prior(self.row['pred']))
            report, files = p.study(out, models, self.panel, self.bank, truth)
            self.assertEqual(json.loads((out/'paid.json').read_text()), report)
            self.assertTrue(all(p.d.digest(out/name) == pin for name, pin in files.items()))
            costs = report['costs']
            self.assertEqual(costs['unsafe_misses_total'], 15)
            self.assertEqual(costs['center_misses'], 2)
            self.assertEqual(costs['second_total'], [18, 35, 50, 50, 50])
            self.assertEqual(costs['pixels'][-1], 1024*(54+50))
            self.assertEqual(costs['full_total'], 54+50)
            self.assertEqual(costs['first_legal_rejected'][5], [0, 1, 0, 0, 0, 0])
            self.assertEqual(report['legal_rejected_second']['measured']['post']['length']['all'][-1], 8)
            with (out/'paid_misses.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len([r for r in rows if r['model'] == 'binary' and r['address'] == 'flags']), 0)
            for model, locations in report['fixed_second'].items():
                for loc, priorities in locations.items():
                    hits = [r for r in rows if r['model'] == model and r['address'] == loc
                            and r['history'] == '0' and int(r['count2'])]
                    for key, stats in priorities.items():
                        self.assertEqual(stats['full'], len(hits))
                        for j, cap in enumerate(p.CAPS):
                            paid = [r for r in hits if 0 < int(r['rank_'+key]) <= cap]
                            self.assertEqual(stats['all'][j], len(paid))
                            self.assertEqual(stats['family'][j], [len(paid), 0, 0, 0, 0, 0])
                            self.assertEqual(stats['center'][j], sum(r['branch'] == '4' for r in paid))


if __name__ == '__main__':
    unittest.main()
