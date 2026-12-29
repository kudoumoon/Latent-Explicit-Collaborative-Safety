"""Synthetic, prefix-local C5 receipts. No research assets required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68B_value import assess
from experiments.E4_68C_future import dispatch as d


def logits():
    result = {}
    for mode in ('neutral', 'refute'):
        x = np.full((336, 3, 10), -3.)
        s = np.zeros((*x.shape, 9))
        s[:, :, 0, 4] = 3.
        s[:, :, 0, 1] = 2.
        s[:, :, 1:, 2 if mode == 'neutral' else 3] = 5.
        result[mode+'_event'] = x if mode == 'neutral' else -x
        result[mode+'_source'] = s
        result[mode+'_q'] = s-1.
    return result


class Dispatch(unittest.TestCase):
    def setUp(self):
        shape = d.SHAPE
        self.base = np.full(shape, 'PASS', dtype='<U7')
        self.base.reshape(-1)[640:] = 'REJECT'
        self.base[-1, 0, 0] = 'UNKNOWN'
        self.bank = dict(counts=np.zeros((*shape, 9), np.int32),
                         refuted=np.zeros((*shape, 9), bool))
        self.pred = logits()

    def test_sealed_split_run_and_fold_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'exit').write_text('0')
            np.savez(root/'split.npz', **self.pred, future=np.full(3, np.nan))
            fits = {f'split{k}': dict(held=list(range(k*28, k*28+28))) for k in range(6)}
            stamp = dict(script=d.digest(d.learn.__file__), cache=d.r.serve.s.CACHE,
                         seg=d.r.SEG, labels=d.r.m.PIN, epochs=24, seed=6801,
                         capture=d.learn.prior(root, 'a68capture3')[1],
                         arms=['split', 'isolated', 'survival', 'set'],
                         fits=d.dump(root/'fits.json', fits),
                         files={'split.npz': d.digest(root/'split.npz')})
            pin = d.dump(root/'done.json', stamp)
            models, receipts = d.load(root, [root, pin])
            self.assertEqual(receipts, {'split6801': pin})
            self.assertNotIn('future', models['split6801']['pred'])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                d.load(root, [root, pin, root, pin])
            fits['split0']['held'][0] = 48
            (root/'fits.json').write_text(json.dumps(fits))
            stamp['fits'] = d.digest(root/'fits.json')
            (root/'done.json').write_text(json.dumps(stamp))
            with self.assertRaisesRegex(ValueError, 'held family'):
                d.load(root, [root, d.digest(root/'done.json')])

    def test_condition_on_the_paid_position_at_each_prefix(self):
        # .4 pays another site. .6 must still read the .4 ray of its own site.
        self.bank['refuted'][0, 0, 0, 4] = True
        self.bank['refuted'][0, 0, 2, 4] = True
        positions = np.full(d.SHAPE, 4)
        positions[0, 0, 0] = 6
        self.bank['counts'][1, 0, 1, 4] = 1
        first = d.r.pay(self.base == 'PASS', positions, self.bank)
        after = d.posterior(self.pred, first, self.bank)
        self.assertEqual(after['flags'][0, 0].tolist(), [0, 1, 5])
        self.assertAlmostEqual(after['risk'][0, 0, 1], 1-1/(1+np.exp(3)+np.exp(-3)))
        self.assertEqual(after['risk'][1, 0, 1], -1)
        self.assertTrue((after['flags'][-1] == -1).all())
        self.bank['refuted'][0, 0, 2, 4] = False
        with self.assertRaisesRegex(ValueError, 'reply binding'):
            d.posterior(self.pred, first, self.bank)
        first = d.r.pay(self.base == 'PASS', positions, self.bank)
        another = d.posterior(self.pred, first, self.bank)
        np.testing.assert_array_equal(after['risk'][..., :2], another['risk'][..., :2])
        self.assertNotEqual(after['risk'][0, 0, 2], another['risk'][0, 0, 2])

    def test_split_matches_archived_decoder_for_center(self):
        self.bank['refuted'][::3, :, 1:, 4] = True
        first = d.r.pay(self.base == 'PASS', np.full(d.SHAPE, 4), self.bank)
        pred = dict(self.pred, future=np.zeros((336, 3, 9, 3)))
        b = assess.decode('split', pred, self.bank['refuted'][..., 4])
        initial = d.prior(self.pred)
        after = d.posterior(self.pred, first, self.bank)
        mask = first[1] == 0
        for key in ('risk', 'site', 'q'):
            np.testing.assert_allclose(initial[key], b[key])
            np.testing.assert_allclose(after[key][mask], b['post_'+key][mask])

    def test_retry_budget_can_end_between_the_reads(self):
        self.bank['counts'][0, 0, 0, 1] = 2
        first = d.r.pay(self.base == 'PASS', np.full(d.SHAPE, 4), self.bank)
        active = np.zeros(d.SHAPE, bool)
        active[0, 0, 0] = True
        second = d.r.pay(active, np.full(d.SHAPE, 1), self.bank)
        score = np.ones(d.SHAPE)
        arm = d.schedule(first, second, score)
        truth = np.full(d.SHAPE, 'CONTACT', dtype='<U11')
        truth[0, 0, 0] = 'PENETRATION'
        one = d.profile(arm, self.base, truth, 1)
        two = d.profile(arm, self.base, truth, 2)
        self.assertEqual((one['first'], one['second'], one['unsafe_pass']), (1, 0, 1))
        self.assertEqual((two['first'], two['second'], two['fixed_second']), (1, 1, 1))
        self.assertEqual(two['pixels'], 2048)
        self.assertEqual(two['unknown'], 1)
        self.assertEqual(two['table']['CONTACT_PASS'], 639)
        second[0, 0, 0, 0] = 4
        with self.assertRaises(ValueError):
            d.schedule(first, second, score)

    def test_full_paid_replay_and_reference_boundary(self):
        # Only the high-prior unresolved case may continue in the single-request gate.
        self.pred['neutral_event'][0, 0, 0] = 0.
        self.bank['refuted'][0, 0, 1, 4] = True
        self.bank['counts'][0, 0, 2, 4] = 10
        self.bank['counts'][0, 0, 0, 2] = 6
        self.bank['counts'][0, 1, 0, 2] = 8  # Low p, high q at first, no retry.
        ids = np.broadcast_to(np.arange(18).reshape(2, 9), (168, 2, 9))
        panel = dict(ids=ids, base=self.base, low=np.zeros((168, 2, 9, 3)),
                     gap=np.zeros((168, 2, 9, 3)), RGB=np.zeros_like(ids))
        truth = np.full(d.SHAPE, 'FREE', dtype='<U11')
        truth[0, 0, :] = 'PENETRATION'
        truth[0, 1, 0] = 'PENETRATION'
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            np.savez(out/'panel.npz', **panel)
            meta = dict(panel=d.digest(out/'panel.npz'), cache=d.r.serve.s.CACHE, physical='fixture')

            def audit(*args):
                (out/'replay_physical.jsonl').write_text('')
                return 0

            def reference(*args):
                for name in ('first', 'second', 'paid'):
                    self.assertTrue((out/f'dispatch_{name}.npz').is_file())
                self.assertTrue((out/'replay_physical.jsonl').is_file())
                return dict(base=self.base, truth=truth, ids=ids)

            with patch.object(d.r.m, 'check', return_value=meta), \
                    patch.object(d.r.m, '_npz', return_value=dict(self.bank, ids=ids)), \
                    patch.object(d, 'audit', side_effect=audit), \
                    patch.object(d.learn, 'supplemental', side_effect=reference):
                report, files = d.run(out, out, out, out, out, {'test': d.prior(self.pred)})
            json.dumps(report, allow_nan=False)
            self.assertTrue(all(d.digest(out/name) == pin for name, pin in files.items()))
            gate = report['gate']['test__retry_post']
            self.assertEqual((gate['first'], gate['second'], gate['fixed']), (640, 1, 2))
            self.assertEqual(report['gate']['test__retry_prior']['fixed'], 1)
            self.assertEqual(report['gate']['test__risk_retry']['first'], 3)
            self.assertEqual(report['center_misses']['actions'], 3)
            self.assertEqual(report['center_unrefuted']['actions'], 2)
            self.assertEqual(report['center_misses']['by_family'], [3, 0, 0, 0, 0, 0])
            center = report['center']['test__post_risk_at_post']['644']
            self.assertEqual((center['first'], center['second'], center['total']), (640, 4, 644))
            self.assertEqual(report['direct']['test__risk_retry']['28']['total'], 28)
            with (out/'dispatch_requests.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2016)
            self.assertEqual([(r['first'], r['second']) for r in rows[:4]],
                             [('4', '2'), ('4', ''), ('4', ''), ('13', '')])
            self.assertEqual(rows[1]['refuted1'], '1')
            self.assertEqual(rows[1]['final'], 'PASS')
            self.assertEqual(rows[2]['final'], 'REJECT')
            self.assertEqual(rows[1002]['final'], 'UNKNOWN')
            self.assertFalse(rows[1002]['first'])
            with np.load(out/'dispatch_second.npz', allow_pickle=False) as f:
                self.assertEqual(f['site__center__test__q'].shape, d.SHAPE)
                self.assertEqual(f['post__center__test__q'].shape, (*d.SHAPE, 9))
            with (out/'dispatch_disagreements.csv').open() as stream:
                cohort = [r for r in csv.DictReader(stream) if r['policy'] == 'center__test__post_risk_at_post']
            self.assertEqual(len(cohort), 4)
            self.assertEqual(sum(bool(r['rank2']) for r in cohort), 3)
            self.assertTrue(all(int(r['rank2']) > 640 for r in cohort if r['rank2']))


if __name__ == '__main__':
    unittest.main()
