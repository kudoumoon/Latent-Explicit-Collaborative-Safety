"""Synthetic tests for independent F3 departure purchases."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.E4_68I_convergence import review as r


class ReviewTest(unittest.TestCase):
    def test_routes_preserve_one_ticket_and_are_action_specific(self):
        grids = np.eye(4, r.f.PATCHES)
        first = r.routes(True, False, *grids, 41)
        second = r.routes(False, True, *grids, 41)
        self.assertEqual(tuple(first), r.METHODS)
        self.assertEqual(list(first.values()), [0, 1, 2, 3, 28, 41, 2, 1])
        self.assertEqual([second['route_a'], second['route_b']], [1, 2])
        with self.assertRaises(ValueError):
            r.routes(False, False, *grids, 0)

    def test_strict_receipt_noncenter_and_local_refutation(self):
        tile = np.full((3, 12, 12), 2.)
        ray = np.zeros((12, 12, 2))
        ray[:, :, 0] = 1.
        actions = np.zeros((34, 2))
        actions[0, 0] = 1.
        tile[2, 6, 6] = .6
        tile[0, 1, 1] = .5
        tile[1, 0, 0] = .3
        record = r.observe(tile, ray, actions, 0)
        self.assertEqual((record['valid'], record['fee'], record['hit']), (429, 429, 0))
        self.assertEqual((record['refute'], record['old_remaining'], record['gap']), (1, 1, 1))
        tile[2, 8, 8] = .2
        tile[2, 3, 5] = 0.
        record = r.observe(tile, ray, actions, 0)
        self.assertEqual((record['refute_with_hit'], record['valid'], record['fee']), (1, 428, 429))
        self.assertEqual(r.observe(tile, ray, actions, 1)['hit'], 0)

    def test_zero_intersection_within_parent_is_not_request_complementarity(self):
        a = np.array([[1, 0]] * 3 + [[0, 1]] * 3, bool)
        y = np.array([[1, 0]] * 6, bool)
        result = r.concentration(a, ~a, y)
        self.assertEqual((result['matched_within_parent'], result['net_one_sided']), (0, 6))
        a[0, 0] = False
        self.assertEqual(r.concentration(a, ~a, y)['matched_within_parent'], 1)

    def test_disputed_contact_and_free_center_cannot_be_overwritten(self):
        a = np.array([[True, True, False, False]])
        b = np.array([[True, False, True, False]])
        center = np.array([[False, True, False, True]])
        np.testing.assert_array_equal(r.shadow(a, b, center, ~a), [[1, 1, 1, 0]])
        m = a ^ b
        expectation = r.expected_same_count(m, center & m, a, ~a)
        self.assertEqual(expectation, dict(danger=.5, free=0., contact=.5))

    def test_paired_support_and_annotation_are_distinct(self):
        before = np.array([0, 0, 1, 1], bool)
        after = np.array([1, 0, 0, 1], bool)
        contact = np.array([0, 0, 1, 0], bool)
        change = r.paired(before, after, after, contact)
        self.assertEqual(change['net'], dict(n=0, danger=1, free=0, contact=-1))
        self.assertEqual(change['lost']['contact'], 1)

    def test_complete_ledger_and_scoring(self):
        a, b, center, y, contact = [np.zeros(r.SHAPE, bool) for _ in range(5)]
        a[0, 0], b[38, 33] = True, True
        y.flat[:345] = True
        contact.flat[-4:] = True
        zeros = np.zeros((*r.SHAPE, 1), bool)
        tables = {key: dict(noncenter=zeros, center=zeros) for key in ('sync', 'source', 'static')}
        sync = zeros.copy()
        sync[0, 0, 0] = True
        tables['sync']['noncenter'] = sync
        blank = dict.fromkeys((*r.FLAGS, 'moving', 'refute_with_hit', 'refute_with_old'), 0)
        records = [dict(h=h, d=d, a=int(a[h, d]), b=int(b[h, d]), patch=0, method=m,
                        fee=r.FEE, center=0, valid=0, **blank)
                   for h, d in ((0, 0), (38, 33)) for m in r.METHODS]
        with self.assertRaises(ValueError):
            r.check_book(records[:-1], a, b)
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/'targets.npz'
            bank = Path(tmp)/'replies.npz'
            np.savez(target, y=y, contact=contact)
            np.savez(bank, center=center, **dict.fromkeys(r.FLAGS, zeros))
            with patch.object(r, 'TARGET', r.digest(target)), patch.object(r, 'REPLIES', r.digest(bank)), \
                    patch.object(r.f, 'annotations', return_value=tables):
                rows, report = r.score(records, a, b, center, target, bank)
                self.assertEqual(len(rows), 2*len(r.METHODS))
                self.assertEqual(report['methods']['route_a']['extra_depth'], 858)
                self.assertEqual(report['strata']['disputed']['contact'], 1)
                self.assertEqual(report['methods']['site']['events']['empty']['n'], 2)
                self.assertEqual(report['methods']['point']['events']['sync_without_hit']['n'], 1)
                self.assertEqual(report['methods']['point']['events']['hit_and_sync']['n'], 0)
                self.assertEqual(report['paired']['route_a_vs_route_b']['shadow']['net']['n'], 0)
                self.assertIsNone(report['decision'])
                json.dumps(report, allow_nan=False)
                records[0]['hit'] = 1
                with self.assertRaisesRegex(ValueError, 'receipt drift'):
                    r.score(records, a, b, center, target, bank)
