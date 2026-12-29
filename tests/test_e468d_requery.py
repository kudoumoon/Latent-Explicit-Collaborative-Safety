import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.E4_68D_update import requery as r


class RequeryTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[[12, 10, 13, 11, 390], [13, 390, -1, -1, -1],
                              [22, -1, -1, -1, -1], [-1]*5]])
        self.mask = self.ids >= 0
        self.anchors = r.training_anchors(self.ids)

    def test_nominal_anchor_deduplication(self):
        np.testing.assert_array_equal(self.anchors, [[[0, 1, 2, 3, 4], [0, 1, -1, -1, -1],
                                                       [0, -1, -1, -1, -1], [-1]*5]])
        used, left = r.remaining(torch.as_tensor(self.mask), torch.as_tensor(self.anchors))
        self.assertFalse((used & left).any())
        self.assertFalse(left[0, 1, 2:].any())
        self.assertFalse(left[0, 2:].any())

    def test_priority_rules_and_no_slot_fabrication(self):
        segment = np.zeros((*self.mask.shape, 4))
        segment[..., 0] = self.mask
        segment[0, 0, 3] = [0, 0, 1, 0]
        dev = dict(ids=self.ids, segment=segment, geo=np.ones((*self.ids.shape, 96)))
        first = self.anchors[..., 0]
        result = r.rules(dev, first, {'H': self.anchors[..., :4]})
        np.testing.assert_array_equal(result['H'], [[1, 1, -1, -1]])
        np.testing.assert_array_equal(result['same'], [[1, 1, -1, -1]])
        np.testing.assert_array_equal(result['other'], [[4, 1, -1, -1]])
        np.testing.assert_array_equal(result['complement'], [[3, 1, -1, -1]])

    def test_conditional_loss_uses_only_observed_misses_and_remaining_sites(self):
        proof = torch.zeros(self.mask.shape, dtype=torch.bool)
        proof[0, 0, 0] = True
        first = torch.zeros(self.mask.shape, dtype=torch.double, requires_grad=True)
        second = torch.zeros((*self.anchors.shape, 5), dtype=torch.double, requires_grad=True)
        loss, _ = r.objective((first, second), proof, torch.as_tensor(self.mask),
                              torch.as_tensor(self.anchors))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(second.grad[0, 0, 0].abs().sum(), 0)
        self.assertEqual(second.grad[0, 0, 1, 1], 0)
        self.assertLess(second.grad[0, 0, 1, 0], 0)
        self.assertGreater(second.grad[0, 1, 0, 1], 0)
        self.assertEqual(second.grad[0, 2:].abs().sum(), 0)

    def test_paid_miss_only_and_no_duplicate(self):
        first = self.anchors[..., 0]
        second = np.array([[[4, 1], [1, 1], [-1, -1], [-1, -1]]])
        proof = np.zeros_like(self.mask)
        proof[0, 0, 4] = True
        proof[0, 1, :2] = True
        initial, paid, source, hit, *_ = r.replay(self.ids, proof, first, second)
        np.testing.assert_array_equal(initial, [[False, True, False, False]])
        np.testing.assert_array_equal(paid, [[True, False, False, False]])
        np.testing.assert_array_equal(source[0, 0], [390, 10])
        self.assertTrue((source[0, 1:] == -1).all())
        self.assertEqual(hit.sum(), 1)
        self.assertTrue(hit[0, 0, 0])
        second[0, 0, 1] = 0
        with self.assertRaisesRegex(ValueError, 'repeated'):
            r.replay(self.ids, proof, first, second)

    def test_blind_and_geometry_controls(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(68)
            h = torch.randn(1, 6, 2, 8, dtype=torch.double)
            geo = torch.rand((*self.ids.shape, 96), dtype=torch.double)
            moves = torch.randn(1, 4, 2, dtype=torch.double)
            segment = torch.rand((*self.ids.shape, 4), dtype=torch.double).softmax(-1)
            args = dict(geo=geo, segment=segment, moves=moves, mask=torch.as_tensor(self.mask),
                        index=torch.arange(5).view(1, 1, -1).expand(1, 4, 5),
                        anchors=torch.as_tensor(self.anchors),
                        slot=torch.as_tensor(self.ids // r.native.TILES))
            for mode in r.FITS:
                model = r.Requery(mode, channels=8, width=6).double()
                first, second = model(h, **args)
                if mode == 'blind':
                    torch.testing.assert_close(second[0, 0, 0], second[0, 0, 4])
                else:
                    self.assertFalse(torch.equal(second[0, 0, 0], second[0, 0, 4]))
                if mode == 'pairGeo':
                    torch.testing.assert_close((first, second), model(h*2, **args))
                rev = {k: v.flip(1) for k, v in args.items()}
                torch.testing.assert_close((first.flip(1), second.flip(1)), model(h, **rev))
                (first.sum()+second.sum()).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_synthetic_full_ledger_reconciles_costs(self):
        active = np.tile(r.native.USE, (23, 1))
        ids = np.where(active[..., None], np.array([10, 390]), -1)
        x = dict(ids=ids, group=np.arange(23) % 11, mask=ids >= 0)
        labels = np.full(active.shape, 'FREE', dtype='U7')
        labels[active] = ['BLOCK']*139+['CONTACT']*3+['FREE']*617
        proof = np.zeros_like(x['mask'])
        proof[..., 1][active] = [True]*105+[False]*654
        y = dict(labels=labels, proof=proof, witness=proof.any(-1))
        for seed in r.c3.SEEDS:
            for anchor in r.ANCHORS:
                key = anchor+str(seed)
                p = np.where(active, .5, np.nan)
                x['risk_'+key] = p
                x['queue_'+key] = r.c3.layer.schedule(p[..., None])[0][..., 0]
                x['order_'+key] = np.where(active[..., None], [0, 1, -1, -1], -1)
                x['second_'+key] = np.repeat(np.where(active, 1, -1)[..., None], len(r.ARMS), -1)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            summary = r.score(out, x, y)
            json.dumps(summary, allow_nan=False)
            with (out/'requery.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 759*3*2)
            ledger = summary['results']['H2401']
            self.assertEqual(ledger['queue_geo']['total_reads'], 184)
            self.assertEqual(ledger['all']['other_only'], 105)
            self.assertEqual(ledger['alarm_geo']['missing_second'], 34)
            self.assertEqual(ledger['all']['arms']['pair']['extra'], 105)


if __name__ == '__main__':
    unittest.main()
