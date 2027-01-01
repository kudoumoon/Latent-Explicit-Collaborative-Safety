"""Synthetic checks for M43. No project datasets or checkpoints."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experiments.E4_68M_relations as package

import numpy as np

from experiments.E4_68M_relations import path_score as s


class PathScore(unittest.TestCase):
    def test_strict_half_and_validity(self):
        p = np.zeros((1, 34, 4))
        p[0, 0] = [0., .5, np.nextafter(.5, 1.), 1.]
        mask = np.array([[True, True, True, False]])
        np.testing.assert_array_equal(s.support(p, mask)[0, 0], [False, False, True, False])
        with self.assertRaisesRegex(ValueError, 'binary'):
            s.support(p, mask, True)
        for bad in [np.nan, np.inf, -.0001, 1.0001]:
            p[0, 0, 3] = bad
            with self.assertRaisesRegex(ValueError, 'domain'):
                s.support(p, mask)

    def test_brier_known_classes_and_unequal_groups(self):
        p = np.array([1., .5, .75, 1.])
        labels = np.array([0, 0, 1, 1])
        group = np.array([4, 4, 4, 8])
        r = s.brier(p, labels, group)
        self.assertEqual((r['hits'], r['wrong']), (1, 2))
        self.assertEqual(r['brier'], (0.25+.75**2+1)/4)
        self.assertAlmostEqual(r['macro_brier'], ((.25+.75**2)/3+1)/2)
        self.assertEqual(r['macro_brier_pos'], .125)
        self.assertEqual(r['components_brier_pos'], 1)
        self.assertIsNone(r['by_component']['8']['brier_pos'])
        with self.assertRaisesRegex(ValueError, 'certified'):
            s.brier(p, np.array([0, 2, 3, 1]), group)

    def test_own_bounds_monotonic_and_masked(self):
        z = {'hy_min': np.zeros((1, 34, 2), bool), 'hy_max': np.ones((1, 34, 2), bool)}
        face = np.zeros((1, 34), bool)
        face[0, 0] = True
        valid = np.array([[True, False]])
        ctx = dict(source=np.ones((3, 1, 2)), fixed=np.zeros_like(face, float))
        laws = [(np.array([2.]), np.array([-1.]))]*3
        arrays = {}
        lo, hi = s.extremes(z, 'hy', valid, ctx, laws, face, arrays)
        self.assertFalse(hi[0][0, :, 1].any())
        np.testing.assert_array_equal(arrays['own_hy_min'], face)
        self.assertTrue(arrays['own_hy_max'].all())
        for a, b in zip(lo, hi):
            s.bracket(a, b, b, 'test')
            with self.assertRaisesRegex(ValueError, 'envelope'):
                s.bracket(b, a, b, 'test')
        laws[0][0][0] = 0
        with self.assertRaisesRegex(ValueError, 'nonmonotone'):
            s.extremes(z, 'hy', valid, ctx, laws, face, arrays)

    def test_forced_and_changeable_errors_keep_normal_contact(self):
        y = np.zeros((2, 34), bool)
        y[:, 0] = True
        contact = np.zeros_like(y)
        contact[1, 1] = True
        owner = dict(ids=np.arange(2), linked=np.array([True, False]), y=y, contact=contact)
        low = np.zeros_like(y)
        low[1, 2] = True
        high = low.copy()
        high[1, :2] = True
        independent = low.copy()
        independent[1, 1] = True
        learned = independent.copy()
        learned[1, 0] = True
        r = s.limits(low, high, independent, learned, owner)
        self.assertEqual(r['all_all']['can_fix'], dict(danger=1, free=0, contact=1))
        self.assertEqual(r['all_all']['cannot_fix'], dict(danger=1, free=1, contact=0))
        self.assertEqual(r['remote_all']['still_wrong'], dict(danger=0, free=0, contact=1))
        self.assertEqual(r['remote_original']['variable'], dict(danger=1, free=0, contact=0))
        learned[0, 0] = True
        with self.assertRaisesRegex(ValueError, 'learned'):
            s.limits(low, high, independent, learned, owner)

    def test_replay_rejects_local_and_remote_drift(self):
        hit = np.zeros((40, 34, 2), bool)
        valid = np.ones((40, 2), bool)
        valid[0, 1] = False
        gap = np.zeros_like(hit[:39], float)
        gap[0, 0] = [-.001, -.01]
        risk = np.zeros((40, 34))
        old = dict(hy_joint_gap=gap, own_hy_joint_risk=risk.copy())
        fields = dict(own_hy_mean_risk=risk)
        s.replay('hy', hit, valid, fields, old)
        gap[0, 0, 0] = -.01
        with self.assertRaisesRegex(ValueError, 'support'):
            s.replay('hy', hit, valid, fields, old)
        hit[0, 0, 0] = True
        risk[-1, 0] = np.nextafter(0., 1.)
        with self.assertRaisesRegex(ValueError, 'risk'):
            s.replay('hy', hit, valid, fields, old)

    def test_no_truth_before_archiving_predictions(self):
        args = list(map(Path, 'out fit oldscore reference density site owner model swaps'.split()))
        meta = dict(script='digest', oldfit=s.ac.OLDFIT, fit=s.sc.al.c.ir.PINS['fit'],
                    site=s.sc.al.c.SITE, clock=s.sc.al.CLOCK, files={'sites.npz': 'digest'})
        pc = SimpleNamespace(ARMS=['hy'], MODES=['mean'], __file__='pc.py')
        events = []

        def load(out, folder, key):
            events.append(folder.name)
            return nullcontext({})

        def save(out, filename, **fields):
            self.assertEqual(set(fields), {'hy_mean_pick'})
            events.append(filename)
            return 'archive'

        # Stop as soon as evaluation starts. Its labels should be inaccessible
        # until after the archive is closed.
        with (patch.object(package, 'path_coupling', pc, create=True),
              patch.object(Path, 'read_bytes', return_value=json.dumps(meta).encode()),
              patch.object(s, 'pinned', return_value=s.sc.al.c.SITE),
              patch.object(s, 'digest', return_value='digest'),
              patch.object(s, 'load', load), patch.object(s, 'save', save),
              patch.object(s, 'predict', return_value=dict(hy_mean_pick=np.array([0]))),
              patch.object(s.np, 'load', side_effect=RuntimeError('opening site truth'))):
            with self.assertRaisesRegex(RuntimeError, 'site truth'):
                s.main(*args)
        self.assertEqual(events, ['fit', 'oldscore', 'reference', 'predictions.npz',
                                  'owner', 'model', 'swaps'])

    def test_direction_and_physical_first(self):
        # Exercise the frozen population and full-grid nomination with small site grids.
        mask = np.ones((39, 105), bool)
        mask[-1, 75:] = False
        label = np.where(mask[:, None] & np.ones((39, 34, 1), bool), 1, 3)
        label[:-1, 2, :100] = 0
        label[-1, 2, :75] = 0
        label[:, 3, :20] = 0
        label[:12, 4, 0] = 0
        label[0, 4, 1:36] = 0
        label[:7, 1, :53] = 2
        self.assertEqual(int((label == 0).sum()), 4702)
        comp, fold = np.arange(39) % 11, np.arange(39) % 4
        gap = np.choose(label, [-.01, .01, 0., np.nan])
        loc = dict(masks_active=mask, component=comp, fold=fold, lower_m=gap, upper_m=gap)
        p = np.where(label == 0, .75, .25)
        a = np.zeros((39, 34, 3))
        a[:, 2, 0], a[:, 3, 0] = 1., -1.
        pick = np.zeros((39, 34), int)
        pick[0, 2] = -1
        pick[1, 3] = 30
        arrays = dict(action=a, valid=mask, fold=fold, hy_learned_pick=pick)
        r = s.locations(arrays, {'hy_learned': p}, loc, dict(component=comp), ['hy_learned'])
        self.assertEqual(r['hy_learned']['top'], [88, 1, 0, 0, 1])
        self.assertEqual(r['hy_learned']['equal_actions'], dict(n=3095, wins=3095, ties=0))
        self.assertEqual(len(arrays['local_rows']), 4702+133137)


if __name__ == '__main__':
    unittest.main()
