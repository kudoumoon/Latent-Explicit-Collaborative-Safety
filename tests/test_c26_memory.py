from dataclasses import replace
import json
import unittest

import numpy as np

from experiments.E4_67C26_update import memory as m
from wms.spatial import Config, FREE, INDEX, Snapshot, _target_cells


def records(points):
    values = np.zeros(len(points), m.SURF)
    values['p'] = points
    values['pixel'] = np.arange(len(points))
    values['t'] = 8
    return values


class Memory(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([1., 0.])
        self.line = m.d.path(self.axis, .8)
        cells = _target_cells(self.line, m.Body(), .15)
        free = np.zeros(len(cells), FREE)
        free['cell'] = cells
        free['t'] = 5
        self.snap = Snapshot(Config(), 12, 12., (0., 0., 1.), records([[2., 0., 1.]]),
                             free, np.empty(0, INDEX))

    def test_replacement_after_early_stop(self):
        paid = records([[.8, 0., 1.], [.51, 0., 1.], [.37, .3, 1.]])
        before = self.snap.digest()
        for rule, index in [('entry', 1), ('deepest', 0)]:
            updated, slot, why = m.retain(self.snap, paid, self.axis, .8, rule)
            self.assertIsNone(why)
            self.assertEqual(slot, 0)
            self.assertEqual(updated.surface[slot]['pixel'], index)
            self.assertEqual(updated.surface[slot]['t'], 8)
            self.assertEqual(updated.payload, self.snap.payload)
            self.assertIs(updated.free, self.snap.free)
            short = updated.query('retry', m.d.path(self.axis, .4))
            self.assertEqual(short['decision'], 'REJECT' if index == 1 else 'PASS')
        self.assertEqual(self.snap.digest(), before)

    def test_missing_coverage_never_supplied_by_a_miss(self):
        snap = replace(self.snap, free=self.snap.free[1:])
        kept, slot, _ = m.retain(snap, records([[.75, 0., 1.]]), self.axis, .4, 'current')
        self.assertIsNone(slot)
        self.assertIs(snap, kept)
        self.assertEqual(kept.query('miss', self.line)['decision'], 'UNKNOWN')
        self.assertEqual(m.evidence(kept, self.line)[0]['missing'], 1)

    def test_last_and_duplicate_witness(self):
        for n in (1, 2):
            snap = replace(self.snap, surface=records([[.7, 0., 1.]]*n))
            full, *parts = m.evidence(snap, self.line)
            self.assertEqual(len(parts), 4)
            self.assertEqual(full['sole_surface'], 0 if n == 1 else None)
            self.assertEqual(full['prior_free'], len(snap.free))
            self.assertEqual(full['prior_strict'], n)
            self.assertEqual(parts[0]['strict'], [])
            self.assertEqual(parts[-1]['strict'], list(range(n)))
            _, victim, why = m.retain(snap, records([[.32, 0., 1.]]), self.axis, .4, 'entry')
            self.assertIsNone(victim)
            self.assertEqual(why, 'no_unreachable_victim')

    def test_tangent_and_behind_are_not_strict(self):
        points = records([[.5, .2, 1.], [-1., 0., 1.], [.5, 0., 1.6]])
        self.assertTrue(np.isinf(m.first_entry(points['p'], self.axis)).all())
        self.assertIs(m.retain(self.snap, points, self.axis, .8, 'entry')[0], self.snap)

    def test_bad_depth_fails_only_when_purchased(self):
        old = np.ones((480, 832))
        fresh = old.copy()
        fresh[0, 0] = np.nan
        values, _, delta = m.review(old, fresh, np.eye(4), 1)
        self.assertEqual(values[0]['pixel'], m.HIGH+32)
        self.assertEqual(delta.sum(), 0.)
        with self.assertRaises(ValueError):
            m.review(old, fresh, np.eye(4), 0)

    def test_continuous_v3_synthetic_schema(self):
        poses = np.tile(np.eye(4), (13, 1, 1))
        poses[:, :3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        poses[:, 1, 3] = np.linspace(-1., 0., 13)
        poses[:, 2, 3] = 1.
        snap, events = m.history(np.full((13, 60, 80), 1.5), poses)
        axes = np.array([[1., 0.], [-1., 0.]])
        queries = [[snap.query('test', m.d.path(a, l)) for l in m.d.LENGTHS] for a in axes]
        base, trace = m.trace(snap, events, axes, queries)
        self.assertEqual(base.shape, (2, 3))
        self.assertEqual(len(events), 13)
        json.dumps(trace, allow_nan=False, default=lambda x: x.tolist())

    def test_local_contradiction_does_not_remove_other_support(self):
        past = np.array([[.3, 0., 1.], [.29, 0., 1.], [.28, 0., 1.]])
        current = np.array([[2., 0., 1.], [.1, 0., 1.], [.28, 0., 1.]])
        delta = current[:, 0]-past[:, 0]
        seg = m.compare_segments(past, current, delta, self.axis, .8)[0]
        self.assertEqual(seg, dict(old=3, fresh=2, contradicted=1,
                                    occluded=1, within_tolerance=1))

    def test_no_reviews_all_denominators_preserved(self):
        base = np.full((m.d.N, 2, 3), 'REJECT')
        dataset = np.full(base.shape, 'PENETRATION')
        rows = [[dict(arm=arm, tile=None, written=None, blocked=None,
                      proof=None, after=['REJECT']*3) for arm in m.ARMS
                 for j in range(6)] for _ in range(m.d.N)]
        report = m.score(base, dataset, rows)
        self.assertEqual(report['early']['reads'], 0)
        self.assertEqual(report['early']['requests']['actions'], 1008)
        self.assertEqual(report['early']['ordered']['2_1']['actions'], 336)
        json.dumps(report, allow_nan=False)
