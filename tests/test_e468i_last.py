"""Synthetic single-frame I6 service and bookkeeping checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68I_convergence import last as mod


class GuardedGrid:
    """Disallow all storage reads outside the paid departure pixels."""

    def __init__(self, test, values):
        self.test = test
        self.values = values
        self.calls = 0

    def __getitem__(self, idx):
        self.calls += 1
        frame, y, x = idx
        self.test.assertEqual(frame, 48)
        self.test.assertEqual(set((y*624+x).tolist()),
                              {i*624+j for i in range(12) for j in range(12)} - {6*624+6})
        return self.values


class LastTest(unittest.TestCase):
    def test_only_143_noncenters_even_when_missing(self):
        values = np.ones(143, np.float32)
        values[40] = 0.
        depth, valid = GuardedGrid(self, values), GuardedGrid(self, values > 0)
        result = mod.buy(depth, valid, 0, np.eye(3), np.eye(3)[:, :2], np.zeros(2))
        self.assertEqual((depth.calls, valid.calls), (1, 1))
        self.assertEqual((result['depth_bytes'], result['mask_bytes']), (572, 143))
        self.assertEqual((result['valid'], result['fee'], result['conflict_pixels']), (142, 143, 1))
        valid.values[40] = True
        with self.assertRaisesRegex(ValueError, 'validity'):
            mod.buy(depth, valid, 0, np.eye(3), np.eye(3)[:, :2], np.zeros(2))

    def test_projection_matches_three_frame_reference_for_selected_action(self):
        rng = np.random.default_rng(3)
        tile = rng.uniform(.03, 1.5, size=(3, 12, 12)).astype(np.float32)
        tile[2, 2, 1] = 0.
        k = np.diag([10., 10., 1.])
        basis = np.eye(3)[:, :2]
        actions = np.array([[.4, .2], [.1, .6]])
        y, x = np.indices((12, 12))
        old = mod.f.review(tile.astype(float), mod.f.rays(x, y, k, basis), actions)
        raw = tile[2].ravel()[mod.i3.EXTRA]
        for d in range(2):
            record = mod.buy(GuardedGrid(self, raw), GuardedGrid(self, raw > 0),
                             0, k, basis, actions[d])
            self.assertEqual(record['conflict_pixels'], old['extra48'][d])

    def test_switch_uses_only_prequery_center(self):
        scores = np.zeros((1, 2, 1560))
        scores[0, :, 30:32] = 1.
        previous = [dict(h=0, d=d, center=d, method='geometry', patch=15) for d in range(2)]
        plans = mod.schedule(previous, scores)
        self.assertEqual([p['patch'] for p in plans], [15, 30, 15, 30, 15, 30, 30, 15])
        scores[0, 1, 4] = np.nan
        with self.assertRaises(ValueError):
            mod.schedule(previous, scores)

    def test_old_frames_cannot_supply_a_paid_proxy(self):
        target = {}
        for key in ('source', 'static', 'future'):
            t = np.array([[0, 0, frame, i, 1] for i, frame in enumerate((36, 42, 48))])
            target[key+'_center'] = t
            target[key+'_noncenter'] = t
        for field in mod.last_tables(target).values():
            self.assertEqual(np.flatnonzero(field['noncenter'][0, 0]).tolist(), [2])
            self.assertEqual(np.flatnonzero(field['center'][0, 0]).tolist(), [0, 1, 2])

    def test_receipt_comparison_rejects_changed_pixels_or_hash(self):
        with TemporaryDirectory() as folder:
            old = Path(folder)
            receipt = dict(h=0, d=3, method='geometry', patch=11, a=1, b=0, center=0,
                           hit=1, conflict_pixels=2, fee=429)
            mod.f.csv_write(old/'receipts.csv', [receipt])
            mod.f.csv_write(old/'plans.csv', [dict(patch=11)])
            hashes = {p.name: mod.digest(p) for p in old.iterdir()}
            proof = old/'done.json'
            proof.write_text(json.dumps(dict(files=hashes)))
            with patch.object(mod, 'REVIEW', mod.digest(proof)), \
                    patch.object(mod, 'PLANS', hashes['plans.csv']):
                current = dict(receipt, fee=143)
                mod.verify_review(old, [current])
                with self.assertRaisesRegex(ValueError, 'projection mismatch'):
                    mod.verify_review(old, [dict(current, conflict_pixels=3)])
                (old/'plans.csv').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'ledger integrity'):
                    mod.verify_review(old, [current])

    def test_shadow_and_proxy_separate(self):
        a, b, y, center, contact = [np.zeros((39, 34), bool) for _ in range(5)]
        a[0, 0] = y[0, 0] = True
        b[0, 1] = contact[0, 1] = True
        base = dict(h=0, source=0, static=0, static_added=0, source_added=0, valid=143,
                    depth_bytes=572, mask_bytes=143)
        records = [dict(**base, d=0, sync=1, sync_added=1, hit=0),
                   dict(**base, d=1, sync=0, sync_added=0, hit=1)]
        results, _ = mod.summarize(records, a, b, center, y, contact)
        self.assertEqual(results['events']['annotated_without_hit']['danger'], 1)
        self.assertEqual(results['events']['new_projection_without_annotation']['contact'], 1)
        self.assertEqual(results['shadow']['missed'], 1)
        self.assertEqual(results['shadow']['false_contact'], 1)
        self.assertEqual(results['payload_bytes'], 1430)
        json.dumps(results, allow_nan=False)
