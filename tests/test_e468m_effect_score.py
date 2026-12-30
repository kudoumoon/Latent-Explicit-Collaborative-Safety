"""Synthetic CPU tests of M9b teacher, local losses and matched alarm scoring."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import effect_fit as fit, effect_score as es


class EffectTeacher(unittest.TestCase):
    def test_mirror_clock_and_true_active_sites_match_analytic_sweep(self):
        point = np.tile([[.6, 0., 0.], [0., .5, .6], [.1, 0., 0.]], (6, 1, 1))
        action = np.tile([[0., 0., 0.], [.4, 0., 0.], [0., .5, 0.]], (6, 1, 1))
        mask = np.zeros((6, 3), bool)
        mask[:3, :2] = True
        past = np.repeat(point[:, None], 3, 1)
        past[0, :, 0, 0] += [.1, .2, .4]
        past[1, :, 0, 0] -= [.4, .2, .1]
        past[2, :, 1, 2] += [.2, .3, .1]
        target = es.teacher(point, past, action, mask)
        self.assertAlmostEqual(target[0, 0, 0], .5)
        self.assertAlmostEqual(target[1, 1, 0], 1/(1+np.exp(2.)))
        self.assertFalse(target[:, :, 2].any())
        self.assertFalse(target[3:].any())
        plane = np.tile(np.diag([1., 1., 0.]), (6, 1, 1))
        gap = fit.mm.clearance(*(torch.from_numpy(x) for x in
                                 (point, past-point[:, None], plane, action)))
        expected = mask[:, None]*torch.sigmoid(-gap/fit.mm.RADIUS).numpy()
        np.testing.assert_allclose(target, expected, atol=1.e-10, rtol=0.)
        action[1, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'triples'):
            es.teacher(point, past, action, mask)

    def test_signed_then_max_per_site_ignores_missing_and_stays_within_event(self):
        target = np.zeros((6, 2, 3))
        target[:3, 0, 0] = [.2, .4, .4]
        valid = np.tile([True, True, False], (6, 1))
        q = np.zeros_like(target)
        q[:3, 0, :2] = [[.4, .1], [.2, .3], [.4, .1]]
        q[:, :, 2] = 1.
        q[3:, :, 0] = .5
        errors = es.local_errors(q, target, valid)
        np.testing.assert_allclose(errors['level'][:, 0], [.04, .09, .01, .25, .25, .25])
        np.testing.assert_allclose(errors['change'][:, 0], [.04, .16, .04, 0., 0., 0.])
        self.assertFalse(errors['change'][:, 1].any())
        component = np.repeat([3, 8], 3)
        stats = es.local_summary(errors, component)
        self.assertEqual(stats['change']['n'], 12)
        self.assertAlmostEqual(stats['change']['mean'], .02)
        np.testing.assert_allclose(stats['change']['leave_one'], [0., .04])
        expected = fit.objectives(torch.from_numpy(q*valid[:, None]), torch.from_numpy(target),
                                  'effect')
        for name, value in zip(('level', 'change'), expected):
            self.assertAlmostEqual(stats[name]['mean'], value.item())
        valid[1, 2] = True
        with self.assertRaisesRegex(ValueError, 'alignment'):
            es.local_errors(q, target, valid)
        component[1] = 9
        with self.assertRaisesRegex(ValueError, 'cross-component'):
            es.local_summary(errors, component)


def fixture():
    action = np.zeros((6, 34, 3))
    action[:, 2::2, 0] = action[:, 3::2, 1] = np.arange(1, 17)
    code = np.zeros(action.shape[:2], int)
    code[:, 0] = [2, 0, 0, 3, 1, 1]
    code[0, 2], code[1, 3] = 2, 2
    sources = [np.where(mask, 'BLOCK', 'FREE') for mask in (code % 2, code >= 2)]
    sets = es.ms.dual.enumerate_cases(*sources, action)
    labels = dict(aux=np.full((*code.shape, 5), -1), contact=np.zeros_like(code, bool))
    labels['aux'][0, 0, 1] = 1
    labels['contact'][1, 0] = True
    valid = np.ones((6, 5), bool)
    mask = np.zeros_like(valid)
    mask[:3, 1] = True
    truth = dict(valid=valid, mask=mask, displacement=np.zeros((3, 3, 3)))
    return np.zeros_like(labels['aux'], float), action, labels, code, sets, truth, np.repeat([4, 7], 3)


def prediction(code):
    fixed = np.full(code.shape, -2., np.float32)
    p = 1/(1+np.exp(-fixed))
    active = (code >= 2).astype(np.float32)
    state = np.stack([(1-p)*(1-active), p*(1-active), (1-p)*active, p*active], -1)
    return dict(fixed=fixed, state=state, risk=1-state[..., 0], active=active,
                source=np.full((len(code), 5), -2., np.float32),
                support=np.full((*code.shape, 5), -10., np.float32),
                motion=np.zeros((len(code), 3, 5, 3), np.float32))


@patch.object(es.ms.score, 'SHAPE', (6, 34))
@patch.object(es.ms.score, 'SIZE', 5)
class EffectScore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_roster_and_receipts(self):
        self.assertEqual(es.ARMS, fit.ARMS)
        self.assertEqual(es.ARMS, ('effect', 'geometry', 'misplaced', 'broadcast', 'nochange',
                                   'peak', 'terminal', 'static'))
        material = {k: k for k in es.COMMON}
        meta = dict(**material, architecture='Effect', arms=es.ARMS,
                    files={f'{a}_{s}.npz': 'test' for a in es.ARMS for s in es.ms.SEEDS})
        path = self.root/'done.json'
        path.write_text(json.dumps(meta))
        line = f'{es.digest(path)}  {path}\n'
        for text in ('', line*2):
            (self.root/'dependencies').write_text(text)
            with self.assertRaisesRegex(ValueError, 'receipt'):
                es.manifest(self.root, self.root, material)
        (self.root/'dependencies').write_text(line)
        self.assertEqual(es.manifest(self.root, self.root, material)[0], es.digest(path))
        for field in es.COMMON:
            with self.assertRaisesRegex(ValueError, 'training identity'):
                es.manifest(self.root, self.root, {**material, field: 'changed'})

    def test_frozen_law_floor_and_nonfinite(self):
        path = self.root/'prediction.npz'
        row = dict(risk=np.array([.3]), fixed_prob=np.array([.2]))
        for bad in (.15, np.nan, 1.1):
            np.savez(path, fixed_law_risk=np.array([bad], np.float32))
            with self.assertRaisesRegex(ValueError, 'frozen risk'):
                es.static_risk(path, row)

    @patch('builtins.print')
    def test_all_controls_frozen_alarm_and_mean_before_local_loss(self, _):
        inputs = fixture()
        files, old_files = {}, {}
        for arm in (*es.ARMS, 'material'):
            for k, seed in enumerate(es.ms.SEEDS):
                row = prediction(inputs[3])
                row['support'][0, 0, 1] = np.log((.2, .4, .6)[k])
                if arm == 'static':
                    row['fixed_law_risk'] = row['risk'].copy()
                    row['fixed_law_risk'][0, 0] = (.15, .15, 1.)[k]
                    row['fixed_law_risk'][1, 0] = .8
                if arm == 'material':
                    row['support'][0, 0, 1] = -100.
                path = self.root/f'{arm}_{seed}.npz'
                np.savez(path, **row)
                dest = old_files if arm == 'material' else files
                dest[path.name] = es.digest(path)
        summary, details, changes, cases = es.report(
            self.root, dict(files=files), self.root, dict(files=old_files), *inputs)
        self.assertEqual(set(summary['methods']), {*es.ARMS, 'material'})
        self.assertEqual(summary['methods']['static']['mean']['micro']['original_swap_joint4'], 2)
        self.assertEqual(summary['paired']['material']['mean']['original_swap_joint4']['gain'], 2)
        fixed = summary['fixed_law']['static']['mean']
        self.assertEqual(fixed['micro']['original_swap_joint4'], 0)
        self.assertEqual(fixed['paired']['miss']['gain'], 1)
        self.assertEqual(fixed['paired']['false_contact']['gain'], 1)
        self.assertEqual(changes['static_mean_fixed_law']['original_swap_both']['gain'], [2, 0])
        self.assertLess(cases['static_mean_fixed_law_risk'][0, 0], .5)
        self.assertAlmostEqual(cases['effect_mean_local_level'][0, 0], .16)
        self.assertAlmostEqual(cases['effect_6801_local_level'][0, 0], .04)
        self.assertAlmostEqual(summary['local']['effect']['mean']['level']['mean'],
                               cases['effect_mean_local_level'].mean())
        json.dumps(summary, allow_nan=False)
        es.wide_score.save_private(self.root, details, changes, cases)
