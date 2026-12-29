"""Synthetic snapshots and purchases only. No C5 models or outcomes."""
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.E4_68B_value import memory as b
from wms.spatial import Body, Config, FREE, INDEX, SURF, Snapshot, _target_cells


def fixture(count=2):
    ids = np.tile([b.d.slate(187), b.d.slate(202)], (count, 1, 1))
    low = np.zeros((*ids.shape, 3), int)
    low[..., 0] = 999  # Short requests cannot supply extension counts.
    rgb = np.zeros_like(ids, dtype=float)
    panel = dict(ids=ids, RGB=rgb, old=low.copy(), low=low, C24_H=rgb, C25=rgb, C26=rgb)
    strict = np.zeros((count, 2, 2), int)
    value = np.zeros((*strict.shape, 9))
    return panel, strict, value


class QueueTests(unittest.TestCase):
    def test_only_missing_lengths_count_and_already_proved_pay_at_full_budget(self):
        panel, strict, value = fixture()
        strict[0, 0] = 2
        strict[0, 1, 1] = 5
        value[0, 0, :, 1] = 1.
        value[0, 1, 0, 3] = .4
        value[0, 1, 1, 6] = .9
        value[1, 0, 0, 7] = .8
        panel['base'] = 'not available'
        panel['counts'] = 'never consulted'
        models = dict(B=dict(value=value, site=np.nan))
        plan = b.queues(panel, np.where(strict > 0, -.1, .3), strict, models)
        raw, gap = [plan['names'].tolist().index('B__'+k) for k in ('raw', 'gap')]
        np.testing.assert_array_equal(plan['order'][raw], [0, 1, 2, 3])
        np.testing.assert_array_equal(plan['order'][gap], [2, 1, 3, 0])
        self.assertEqual(plan['site'][raw, 0, 1], 6)
        self.assertEqual(plan['site'][gap, 0, 1], 3)
        self.assertEqual(plan['site'][gap, 0, 0], 1)
        value[..., 0, 0] = np.nan
        with self.assertRaises(ValueError):
            b.queues(panel, np.where(strict, -.1, .3), strict, models)

    def test_geometry_and_rgb_ties(self):
        panel, strict, _ = fixture()
        panel['low'][..., 7, 1:] = 2
        panel['low'][..., 4, 1:] = 2
        panel['low'][..., 2, 2] = 10  # More points, but only one extension.
        panel['RGB'][..., 7] = 2.
        plan = b.queues(panel, np.zeros_like(strict), strict, {})
        picks = dict(zip(plan['names'], plan['site']))
        self.assertTrue((picks['geometry__gap'] == 4).all())
        self.assertTrue((picks['C16_RGB__gap'] == 7).all())
        self.assertTrue((picks['fixed__raw'] == 4).all())
        with self.assertRaises(ValueError):
            b.queues(panel, np.full(strict.shape, -.002), strict, {})

    def test_ties_weight_two_lengths_but_one_direction(self):
        result = b.ties(np.array([.9, .5, .5, .5]), np.array([1, 0, 1, 2]), 2)
        self.assertEqual(result, dict(low=1, high=3, expected=2., n=3, k=1))
        with self.assertRaises(ValueError):
            b.ties(np.ones(2), np.ones(2), 3)

    def test_frozen_queue_and_address_axes_cross(self):
        plan = dict(order=np.array([[1, 0], [0, 1]]), names=np.array(['a', 'b']))
        fixed = np.array([[[1, 1], [0, 0]], [[0, 1], [1, 0]]], bool)
        c = b.prefix_curves(plan, fixed, ~fixed)
        np.testing.assert_array_equal(c['fixed'][0, 1], [[1, 0], [1, 1]])
        np.testing.assert_array_equal(c['fixed'][1, 0], [[1, 1], [1, 1]])
        self.assertEqual(c['fixed_directions'][1, 0, 0], 1)
        self.assertEqual(c['fixed_directions'][1, 1, 1], 2)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([1., 0.])
        cells = np.unique(np.concatenate([_target_cells(b.d.path(self.axis, l), Body(), .15)
                                          for l in b.d.LENGTHS]), axis=0)
        free = np.zeros(len(cells), FREE)
        free['cell'] = cells
        surface = np.zeros(2, SURF)
        surface['p'] = [[2., 0., 1.], [1.8, 0., 1.]]
        self.snap = Snapshot(Config(), 12, 12., (0., 0., 1.), surface, free, np.empty(0, INDEX))
        self.point = np.zeros(1, SURF)
        self.point['p'] = [.73, 0., 1.]
        self.point['t'] = 8
        self.point['pixel'] = b.m.HIGH+2

    def trial(self, snap, rule='entry'):
        return b.exchange(snap, self.axis, self.point, b.query(snap, self.axis), rule)

    def test_rebuild_from_camera_without_future_replies(self):
        poses = np.tile(np.eye(4), (13, 1, 1))
        poses[:, :3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        poses[:, 1, 3] = [-1., -.9, -.8, -.7, -.6, -.55, -.5, -.55, -.6, -.45, -.3, -.15, 0.]
        poses[:, 2, 3] = 1.
        cam = dict(camera_cv=poses @ np.diag([1., -1., -1., 1.]),
                   K_rgb=b.d.K, t_s=np.arange(13)/24)
        axes = np.stack([self.axis, -self.axis])
        obs = dict(dep=np.full((13, 60, 80), 1.5), axes=axes, loc=[187, 202])
        source = Mock()
        source.numeric.side_effect = [cam, obs]
        panel, _, _ = fixture(1)
        records, margin, strict, peak = b.histories(source, panel['ids'])
        self.assertEqual(source.numeric.call_count, 2)
        self.assertEqual(margin.shape, (1, 2, 2))
        snap, _, _, packed = records[0]
        self.assertLessEqual(packed, peak)
        self.assertLessEqual(peak, b.m.LIMIT)
        for side, axis in enumerate(axes):
            np.testing.assert_array_equal(strict[0, side] > 0,
                                          np.array(b.query(snap, axis)[1:]) == 'REJECT')

    def test_actual_delete_is_distinct_from_rollback(self):
        original = self.snap.digest()
        self.assertEqual(self.trial(self.snap, 'current')['after'], ['PASS']*3)
        result = self.trial(self.snap)
        self.assertEqual(result['after'], ['PASS', 'REJECT', 'REJECT'])
        self.assertEqual(result['removed'], ['PASS']*3)
        self.assertEqual(result['restored'], ['PASS']*3)
        only = self.trial(replace(self.snap, surface=self.snap.surface[:1]))
        self.assertEqual(only['removed'], ['UNKNOWN']*3)
        self.assertEqual(only['restored'], ['PASS']*3)
        self.assertEqual(self.snap.digest(), original)

    def test_unreachable_victim_required_and_existing_proof_preserved(self):
        self.snap.surface[1]['p'] = [.92, 0., 1.]
        margin, strict = b.explicit(self.snap, self.axis)
        self.assertGreater(margin[0], 0.)
        np.testing.assert_array_equal(strict, [0, 1])
        self.assertEqual(self.trial(self.snap)['removed'], ['PASS', 'PASS', 'REJECT'])
        self.assertEqual(self.trial(replace(self.snap, surface=self.snap.surface[1:]))['blocked'],
                         'no_unreachable_victim')
        self.point['t'] = 12
        with self.assertRaises(ValueError):
            self.trial(self.snap)

    def test_paid_only_and_incremental_counts(self):
        panel, strict, _ = fixture(1)
        pose = np.eye(4)
        pose[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
        pose[2, 3] = 1.
        ids = np.array([[b.d.slate(i) for i in (194, 198)]])
        panel['ids'] = ids
        old = np.full((480, 832), 2.)
        fresh = np.full_like(old, np.nan)
        fresh[224:256, 384:416] = .73
        fresh[224:256, 512:544] = 2.
        source = Mock()
        source.numeric.side_effect = [dict(old=old), dict(fresh=fresh)]
        snapshots = [(self.snap, (self.axis, -self.axis), pose, self.snap.payload)]
        plan = b.queues(panel, np.ones_like(strict), strict, {})
        counts = np.full((1, 2, 3, 9), -1, int)
        counts[0, 0, :, 4] = [0, 1024, 1024]
        counts[0, 1, :, 4] = 0
        bank = dict(counts=counts, refuted=np.zeros_like(counts, bool))
        y = np.array([[['FREE', 'PENETRATION', 'PENETRATION'], ['FREE', 'CONTACT', 'FREE']]])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            base, replies = b.physical(out, source, snapshots, plan, bank)
            self.assertEqual(len(replies), 2)
            self.assertEqual(len((out/'memory_physical.jsonl').read_text().splitlines()), 2)
            results, curves = b.evaluate(out, plan, replies, base, y, (1, 2))
            json.dumps(results, allow_nan=False)
            item = results['fixed__raw']['2']
            self.assertEqual(item['fixed'], 2)
            self.assertEqual(item['fixed_directions'], 1)
            self.assertEqual(item['fixed_histories'], 1)
            self.assertEqual(item['writes'], 1)
            self.assertEqual(item['incremental_writes'], 1)
            self.assertEqual(item['current_only']['fixed'], 0)
            self.assertEqual(item['normal_lost'], 0)
            self.assertEqual(item['removed_to_pass'], 2)
            self.assertEqual(item['pixels'], 2048)
            self.assertTrue((curves['fixed'][:, :, -1] == 1).all())
            with (out/'memory_cross.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2*len(results)**2)
