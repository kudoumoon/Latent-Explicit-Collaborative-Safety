"""Synthetic checks of access, retention and candidate denominators."""
import json
import unittest

import numpy as np

from experiments.E4_68H_relations.budgets import audit
from experiments.E4_68H_relations.choice import order


class TestBudgets(unittest.TestCase):
    def setUp(self):
        shape = (39, 34)
        self.hit = np.zeros((*shape, 4, 2), bool)
        self.free = np.zeros((*shape, 2), bool)
        self.trigger = np.zeros((39, 4), int)
        self.sync = np.zeros((*shape, 4), bool)
        self.source = np.zeros_like(self.sync)
        self.y = np.zeros(shape, bool)
        self.contact = np.zeros(shape, bool)
        self.prior = np.zeros(shape)
        self.args = (dict(hit=self.hit), self.free, self.trigger, self.sync, self.source,
                     self.y, self.contact, self.prior)

    def test_access_and_unique_loss(self):
        self.y[0, :4] = True
        self.contact[0, 4] = True
        self.prior[0, 1] = .5
        self.free[0, 2, 0] = True
        self.hit[0, [0, 1, 2, 4, 5], 0, :] = True
        self.hit[0, 0, 1, :] = True
        self.sync[0, 0, 0] = self.sync[0, 1, 3] = True
        self.sync[0, 2, 2:] = True
        self.source[0, 3, :] = True
        report = audit(*self.args, {})
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report['orders'], {})
        self.assertEqual(report['cost']['retain'], dict(tickets=156, kept=78, extra_depth=66924))
        self.assertEqual(report['uncovered_four'], dict(no_projection=1, missed=1, no_sync=1, no_source=3))
        self.assertEqual(report['trigger']['4']['sync'], 1)
        self.assertEqual(report['shared']['4']['sync'], 3)
        self.assertEqual(report['trigger']['4']['new_warning'], dict(block=1, free=0, contact=0))
        second = report['shared']['2'].copy()
        self.assertEqual(second.pop('new_warning'), dict(block=1, free=1, contact=1))
        self.assertEqual(second, report['retain']['first'])
        self.assertEqual((second['slots'], second['gap_slots'], second['hit']), (10, 9, 5))
        self.assertEqual((second['lost_sync'], second['lost_unique_sync']), (2, 1))
        self.assertEqual((second['source'], second['lost_source']), (1, 0))

    def test_gap_only_removes_matching_half_for_selection(self):
        self.y[0, :4] = True
        self.hit[0, :3, 0, 0] = self.free[0, :3, 0] = True
        self.hit[0, :2, 1, 1] = True
        self.hit[0, 3, 2, 1] = self.sync[0, 3, 2] = True
        kept = audit(*self.args, {})['retain']
        for kind in ('sum', 'cover'):
            self.assertEqual((kept[kind]['slots'], kept[kind]['sync']), (5, 0))
            gap = kept['gap_'+kind]
            self.assertEqual((gap['slots'], gap['gap_slots'], gap['sync']), (3, 3, 1))
            self.assertNotIn('new_warning', gap)

    def test_reordered_prefix_equivalent_to_physical_permutation(self):
        rng = np.random.default_rng(68)
        for table in (self.hit, self.free, self.sync, self.source, self.y):
            table[:] = rng.random(table.shape) < .2
        self.prior[:] = rng.random(self.y.shape)
        self.trigger[:] = rng.integers(34, size=self.trigger.shape)
        p = rng.random(self.hit.shape)
        plans = {kind: order(p, kind) for kind in ('first', 'sum', 'cover')}
        for kind in ('sum', 'cover'):
            plans['gap_'+kind] = order(p * ~self.free[:, :, None], kind)
        report = audit(*self.args, {'relation': plans})
        for kind, indices in plans.items():
            rows = report['orders']['relation'][kind]
            self.assertEqual(rows['4'], report['shared']['4'])
            idx = indices[:, None]
            book = dict(hit=np.take_along_axis(self.hit, idx[..., None], 2))
            moved = [np.take_along_axis(v, idx, 2) for v in (self.sync, self.source)]
            ref = audit(book, self.free, self.trigger, *moved, self.y, self.contact, self.prior, {})
            self.assertEqual(rows, ref['shared'])
        plans['cover'][0, :] = 1
        self.assertRaises(ValueError, audit, *self.args, {'relation': plans})
        self.trigger[0, 3] = -1
        self.assertRaises(ValueError, audit, *self.args, {})
