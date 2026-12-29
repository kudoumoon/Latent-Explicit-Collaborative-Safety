"""Synthetic regression cases. No access to experimental archives."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68A_relation import replay as r
from wms.spatial import Body, Config, FREE, INDEX, SURF, Snapshot, _target_cells


def predictions():
    shape = r.c.SHAPE
    risk = np.full(shape, .5)
    site = np.zeros((*shape, 9))
    site[..., 4] = 10.
    site[..., 1] = 1.
    post = site.copy()
    post[..., 3] = 3.
    q = np.zeros_like(site)
    q[..., 1] = .49
    q[..., 3] = .5
    q[..., 4] = .8
    return dict(risk=risk, post_risk=1-risk, q=q, post_q=q, site=site,
                post_site=post, future=np.roll(site, 1, axis=-1))


class Purchases(unittest.TestCase):
    def setUp(self):
        self.row = predictions()
        self.models = {'C25': self.row}
        self.base = np.full(r.c.SHAPE, 'PASS', dtype='<U7')
        self.base[-1] = 'REJECT'
        self.bank = dict(counts=np.zeros_like(self.row['q'], dtype=np.int32),
                         refuted=np.zeros_like(self.row['q'], dtype=bool))

    def test_gate_uses_proposed_tile_and_no_self_reply(self):
        active = self.base == 'PASS'
        for stage, position, buy in (('self', 4, True), ('static', 1, False), ('post', 3, True)):
            info, masks = r.plan(self.row, self.row, stage, active, [4])
            self.assertTrue((info['site'][active] == position).all())
            self.assertTrue((info['site'][~active] == -1).all())
            np.testing.assert_array_equal(masks['evidence'], active & buy)
            np.testing.assert_array_equal(masks['union'], active)
            self.assertEqual(masks['risk_4'].sum(), 4)
        common = dict(self.row, post_q=np.zeros_like(self.row['q']))
        _, post = r.plan(self.row, common, 'post', active, [])
        self.assertTrue(post['evidence'].any())
        self.assertFalse(post['C25_q'].any())

    def test_unpaid_bad_measurement_is_not_used(self):
        site = np.zeros(r.c.SHAPE, dtype=int)
        active = self.base == 'PASS'
        self.bank['counts'][-1, 0, 0, 0] = -1
        paid = r.pay(active, site, self.bank)
        self.assertTrue((paid[:, -1] == -1).all())
        self.assertTrue((paid[:, active] == 0).all())
        with self.assertRaises(ValueError):
            r.pay(~active, site, self.bank)
        self.bank['counts'][0, 0, 0, 0] = 1
        self.bank['refuted'][0, 0, 0, 0] = True
        with self.assertRaises(ValueError):
            r.pay(active, site, self.bank)

    def test_paid_center_stop_and_shadow_queue(self):
        allow = self.base == 'PASS'
        self.bank['counts'][0, 0, 0, 4] = 1
        self.bank['refuted'][0, 0, 1, 4] = True
        self.bank['counts'][0, 0, 1, 3] = 2
        center = r.pay(allow, np.full(r.c.SHAPE, 4), self.bank)
        plans = r.schedules(self.models, 'self', allow)
        self.row['post_site'][center[1] != 0] = np.nan
        self.row['post_risk'][center[1] != 0] = np.nan
        for stage in ('static', 'post'):
            plans.update(r.schedules(self.models, stage, center[1] == 0))
        self.assertTrue((plans['post__C25__risk'][center[1] != 0] == -1).all())
        replies = r.charge(plans, self.base, self.bank, center)
        np.testing.assert_array_equal(replies['post__C25__always__paid'][:, 0, 0, 0], -1)
        np.testing.assert_array_equal(replies['post__C25__always__paid'][:, 0, 0, 1], [3, 2, 0])
        self.assertEqual(replies['static__C25__always__final'][0, 0, 1], 'PASS')
        y = np.full(r.c.SHAPE, 'CONTACT', dtype='<U11')
        y[0, 0, :2] = 'PENETRATION'
        y[-1] = 'PENETRATION'
        results = r.evaluate(plans, replies, center, y, self.base)
        json.dumps(results, allow_nan=False)
        sample = results['post']['C25']['risk_4']
        self.assertEqual(sample['variable'], 4)
        self.assertEqual(sample['fixed'], 2)
        self.assertEqual(sample['variable_fixed'], 1)
        self.assertEqual(sample['total'], 4+allow.sum())
        self.assertEqual(sample['table']['CONTACT_REJECT'], 0)
        self.assertEqual(sample['gained'], 1)
        self.assertEqual(sample['variable_fixed_ties']['low'], 0)
        self.assertEqual(sample['variable_fixed_ties']['high'], 1)
        plans['post__C25__buy_always'][0, 0, 0] = True
        with self.assertRaises(ValueError):
            r.charge(plans, self.base, self.bank, center)

    def test_future_nomination_cannot_read_longer_requests(self):
        before = r.memory_sites(self.models)
        self.row['future'][..., 1:, :] = np.nan
        self.row['site'][..., 1:, :] = np.nan
        after = r.memory_sites(self.models)
        self.assertTrue((before['C25__site'] == 4).all())
        self.assertTrue((before['C25__future'] == 5).all())
        for k in after:
            np.testing.assert_array_equal(after[k], before[k])


class OneSlot(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([1., 0.])
        cells = np.unique(np.concatenate([_target_cells(r.d.path(self.axis, length), Body(), .15)
                                          for length in r.d.LENGTHS]), axis=0)
        free = np.zeros(len(cells), FREE)
        free['cell'] = cells
        surface = np.zeros(1, SURF)
        surface['p'] = [2., 0., 1.]
        self.snap = Snapshot(Config(), 12, 12., (0., 0., 1.), surface, free, np.empty(0, INDEX))
        self.point = np.zeros(1, SURF)
        self.point['p'] = [.73, 0., 1.]
        self.point['t'] = 8
        self.point['pixel'] = r.m.HIGH+1

    def test_equal_byte_exchange_and_rollback(self):
        original = self.snap.digest()
        a = r.exchange(self.snap, self.axis, self.point, 'current')
        b = r.exchange(self.snap, self.axis, self.point, 'entry')
        self.assertIsNone(a['victim'])
        self.assertEqual(a['after'], ['PASS']*3)
        self.assertEqual(b['victim'], 0)
        self.assertEqual(b['written'][1], 8)
        self.assertEqual(b['evicted'][0], [2., 0., 1.])
        self.assertEqual(b['after'], ['PASS', 'REJECT', 'REJECT'])
        self.assertEqual(b['restored'], a['after'])
        self.assertEqual(self.snap.digest(), original)
        json.dumps(b, allow_nan=False)

    def test_no_spare_slot_and_missing_free_space(self):
        snap = replace(self.snap, surface=self.point.copy(), free=self.snap.free[:0])
        outcome = r.exchange(snap, self.axis, self.point, 'entry')
        self.assertEqual(outcome['blocked'], 'no_unreachable_victim')
        self.assertIsNone(outcome['written'])
        self.assertEqual(outcome['after'][0], 'UNKNOWN')

    def test_memory_scoring_separates_lengths(self):
        orders = dict(test__site=np.array([[1, 1]]))
        updates = {(0, s, 1): {rule: r.exchange(self.snap, self.axis, self.point, rule)
                               for rule in ('entry', 'current')} for s in (0, 1)}
        base = np.full((1, 2, 3), 'PASS')
        truth = np.full(base.shape, 'PENETRATION')
        truth[..., 0] = 'FREE'
        counts = np.zeros((*base.shape, 9), dtype=int)
        counts[..., 1:, 1] = 1
        report = r.memory_score(orders, updates, truth, base, counts)['test']['site']
        self.assertEqual(report['purchases'], 2)
        self.assertEqual(report['current']['lost_proof'], [0, 2, 2])
        self.assertEqual([x['fixed'] for x in report['entry']['lengths']], [0, 2, 2])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            r.memory_score(orders, updates, truth, base, np.zeros_like(counts))

    def test_sensor_audit_uses_only_bought_tiles(self):
        poses = np.tile(np.eye(4), (13, 1, 1))
        poses[:, :3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        poses[:, 1, 3] = [-1., -.9, -.8, -.7, -.6, -.55, -.5, -.55, -.6, -.45, -.3, -.15, 0.]
        poses[:, 2, 3] = 1.
        camera = dict(camera_cv=poses @ np.diag([1., -1., -1., 1.]),
                      K_rgb=r.d.K, t_s=np.arange(13)/24)
        obs = dict(dep=np.full((13, 60, 80), 1.5), old=np.full((480, 832), 1.8),
                   axes=np.array([self.axis, -self.axis]), loc=[187, 202])
        fresh = obs['old'].copy()
        fresh[0, 0] = np.nan  # Outside both paid tiles.
        snap, _ = r.m.history(obs['dep'], poses)
        panel = dict(ids=np.array([[r.d.slate(i) for i in obs['loc']]]),
                     base=np.array([[r.decisions(snap, axis) for axis in obs['axes']]]))
        bank = dict(counts=np.zeros((1, 2, 3, 9), int), refuted=np.zeros((1, 2, 3, 9), bool))
        orders = dict(test__site=np.array([[4, 4]]))
        paid = np.full((3, 1, 2, 3), -1, dtype=np.int16)
        with TemporaryDirectory() as temp, patch.object(r.d, 'N', 1), patch.object(r.d, 'Archive') as source:
            source.return_value.numeric.side_effect = [camera, obs, dict(fresh=fresh)]
            updates, _ = r.physical(Path(temp), None, panel, orders, bank, {}, paid)
            self.assertEqual(len(updates), 2)
            log = (Path(temp)/'replay_physical.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(line)['tile'] for line in log], obs['loc'])
