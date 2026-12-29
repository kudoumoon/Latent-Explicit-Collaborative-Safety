"""Synthetic fixtures for the B single-request prototype, no real panel or labels."""
import unittest

import numpy as np
import torch

from experiments.E4_68B_value import learn, service


class SingleRequest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = learn.Reader('set', 3).double().eval()
        self.raw = torch.randn(336, 9, 4, 2, 2, 3, dtype=torch.double)
        self.geom = torch.randn(336, 3, 9, 12, dtype=torch.double)
        self.ids = np.broadcast_to(np.arange(9), (168, 2, 9))
        self.bank = dict(ids=self.ids, counts=np.zeros((168, 2, 3, 9), int),
                         base=np.full((168, 2, 3), 'PASS', dtype='U7'),
                         refuted=np.zeros((168, 2, 3, 9), bool))
        self.stats = learn.a.stats(self.raw, self.geom)
        self.svc = service.Service(self.raw, self.geom, self.ids,
                                   [(self.model, self.stats)]*6, self.bank)

    def test_single_matches_batch_and_ignores_longer_action(self):
        self.bank['counts'][0, 0, 2, 4] = 3
        self.bank['refuted'][0, 0, 1, 4] = True
        self.bank['base'][0, 1, 1:] = 'REJECT'
        batch = learn.forecast(self.model, *learn.a.normalize(self.raw, self.geom, self.stats))
        ref = service.reference(self.svc, {k: v.numpy() for k, v in batch.items()})
        for i, side, j in [(0, 0, 1), (0, 0, 2), (0, 1, 1), (167, 1, 0)]:
            for center in (False, True):
                row = self.svc.read(i, side, j, center)
                service.old.verify(row, self.svc, ref)
        before = self.svc.read(0, 0, 1, True)
        self.geom[0, 2] += 999
        self.bank['counts'][0, 0, 2] = 0
        self.assertEqual(before, self.svc.read(0, 0, 1, True))
        self.assertIn('post', before)
        self.assertNotEqual(before['post']['position'], 4)

    def test_gap_only_consumes_existing_coverage(self):
        initial = self.svc.future(3, 1)
        self.bank['base'][3, 1, 2] = 'REJECT'
        self.geom[7, 1:] = float('nan')
        self.bank['counts'][3, 1] = -1
        selected = self.svc.future(3, 1, gap=True)
        self.assertEqual(initial, self.svc.future(3, 1))
        self.assertEqual(selected['eligible'], [True, False])
        self.assertEqual(selected['priority'], max(initial['value'][0]))
        self.bank['base'][3, 1, 1] = 'REJECT'
        self.assertEqual(self.svc.future(3, 1, gap=True)['priority'], -1.)

    def test_local_miss_cannot_reopen_explicit_rejection(self):
        self.bank['base'][2, 0, 1] = 'REJECT'
        row = self.svc.read(2, 0, 1, center=True)
        self.assertEqual((row['final'], row['reads']), ('REJECT', []))
        self.assertNotIn('post', row)
        self.bank['counts'][2, 1, 2, 4] = 1
        row = self.svc.read(2, 1, 2, center=True)
        self.assertEqual((row['final'], len(row['reads'])), ('REJECT', 1))
        self.assertNotIn('post', row)

    def test_no_unbought_answer_or_label(self):
        a = self.svc.read(34, 0, 2, center=True)
        unused = set(range(9)) - {r['position'] for r in a['reads']}
        self.bank['counts'][34, 0, 2, list(unused)] = 7
        self.assertEqual(a, self.svc.read(34, 0, 2, center=True))
        self.assertEqual(a['final'], 'PASS')
        with self.assertRaises(ValueError):
            self.svc.future(34, -1)
        with self.assertRaises(ValueError):
            self.svc.read(168, 0, 1)

    def test_split_and_survival_are_distinct(self):
        for arm in ('split', 'survival'):
            model = learn.Reader(arm, 3).double().eval()
            svc = service.Service(self.raw, self.geom, self.ids,
                                  [(model, self.stats)]*6, self.bank)
            batch = learn.forecast(model, *learn.a.normalize(self.raw, self.geom, self.stats))
            ref = service.reference(svc, {k: v.numpy() for k, v in batch.items()})
            for center in (False, True):
                service.old.verify(svc.read(17, 0, 2, center), svc, ref)
