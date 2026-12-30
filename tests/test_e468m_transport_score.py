"""Synthetic checks for M8b's paired and fixed-calibration evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import transport_score as ts


def fixture():
    action = np.zeros((6, 34, 3))
    action[:, 2::2, 0] = action[:, 3::2, 1] = np.arange(1, 17)
    code = np.zeros(action.shape[:2], int)
    code[:, 0] = [2, 0, 0, 3, 1, 1]
    code[0, 2], code[1, 3] = 2, 2
    sources = [np.where(mask, 'BLOCK', 'FREE') for mask in (code % 2, code >= 2)]
    sets = ts.ms.dual.enumerate_cases(*sources, action)
    labels = dict(aux=np.full((*code.shape, 5), -1), contact=np.zeros_like(code, bool))
    labels['aux'][0, 0, 1] = 1
    labels['contact'][1, 0] = True
    valid = np.ones((6, 5), bool)
    valid[:, -1] = False
    mask = np.zeros_like(valid)
    mask[:3, 1] = True
    truth = dict(valid=valid, mask=mask, displacement=np.zeros((3, 3, 3)))
    basis = (np.repeat(valid[..., None], len(ts.PATHS), -1),
             np.zeros((*valid.shape, len(ts.PATHS), 3, 3), np.float32))
    return basis, action, labels, code, sets, truth, np.repeat([4, 7], 3)


def prediction(basis, code):
    fixed = np.full(code.shape, -2., np.float32)
    p = 1/(1+np.exp(-fixed))
    active = (code >= 2).astype(np.float32)
    state = np.stack([(1-p)*(1-active), p*(1-active), (1-p)*active, p*active], -1)
    risk = 1-state[..., 0]
    weights = np.zeros_like(basis[0], np.float32)
    weights[..., 0] = basis[0][..., 0]
    return dict(fixed=fixed, state=state, risk=risk, active=active, weights=weights,
                fixed_law_risk=risk.copy(), source=np.full((len(code), 5), -2., np.float32),
                support=np.full((*code.shape, 5), -10., np.float32),
                motion=np.zeros((len(code), 3, 5, 3), np.float32))


@patch.object(ts.ms.score, 'SHAPE', (6, 34))
@patch.object(ts.ms.score, 'SIZE', 5)
class TransportScore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_matching_pins_and_required_configuration(self):
        folder = self.root/'model'
        folder.mkdir()
        material = {k: k for k in ts.COMMON}
        meta = dict(**material, architecture='Transport', paths=ts.PATHS, arms=ts.ARMS,
                    files={f'{a}_{s}.npz': 'test' for a in ts.ARMS for s in ts.ms.SEEDS})
        target = folder/'done.json'
        target.write_text(json.dumps(meta))
        line = f'{ts.digest(target)}  {target}\n'
        for text in ('', line*2):
            (self.root/'dependencies').write_text(text)
            with self.assertRaisesRegex(ValueError, 'receipt'):
                ts.manifest(self.root, folder, material)
        (self.root/'dependencies').write_text(line)
        self.assertEqual(ts.manifest(self.root, folder, material)[0], ts.digest(target))
        for field in ts.COMMON:
            with self.assertRaisesRegex(ValueError, 'training identity'):
                ts.manifest(self.root, folder, {**material, field: 'unexpected'})

    def test_weights_membership_replay_and_risk_invariants(self):
        basis, _, _, code, *_ = fixture()
        row = prediction(basis, code)
        path = self.root/'prediction.npz'
        saved = {}

        def measure(arm, **patches):
            np.savez(path, **{**row, **patches})
            return ts.extra(path, dict(motion=row['motion'], fixed_prob=ts.ms.probability(row['fixed']),
                                        risk=row['risk']), arm, basis, saved)

        measure('transport')
        measure('collapsed')
        w = row['weights'].copy()
        w[0, 4, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'path mass'):
            measure('geometry', weights=w)
        w[0, 4] = 0.
        w[0, 0, :2] = .5
        with self.assertRaisesRegex(ValueError, 'collapse'):
            measure('collapsed', weights=w)
        with self.assertRaisesRegex(ValueError, 'nonstatic'):
            measure('static', weights=w)
        with self.assertRaisesRegex(ValueError, 'membership'):
            measure('redirect', source=row['source']+1.)
        basis[1][0, 0, 1, 1, 2] = .01
        with self.assertRaisesRegex(ValueError, 'motion replay'):
            measure('uniform', weights=w)
        with self.assertRaisesRegex(ValueError, 'changed law'):
            measure('same', fixed_law_risk=row['risk']*.9+.1)
        with self.assertRaisesRegex(ValueError, 'frozen risk'):
            measure('redirect', fixed_law_risk=row['risk']*0.)

    @patch('builtins.print')
    def test_frozen_law_deltas_with_controlled_membership(self, _):
        inputs = fixture()
        files = {}
        for arm in (*ts.ARMS, 'material'):
            for k, seed in enumerate(ts.ms.SEEDS):
                row = prediction(inputs[0], inputs[3])
                row['support'][0, 0, 1] = -1.
                if arm == 'material':
                    del row['fixed_law_risk'], row['weights']
                elif arm == 'redirect':
                    row['fixed_law_risk'][0, 0] = (.15, .15, 1.)[k]
                    row['fixed_law_risk'][1, 0] = .8
                path = self.root/f'{arm}_{seed}.npz'
                np.savez(path, **row)
                files[path.name] = ts.digest(path)
        meta = dict(files=files)
        summary, details, changes, cases = ts.report(self.root, meta, self.root, meta, *inputs)
        self.assertEqual(set(summary['methods']), {*ts.ARMS, 'material'})
        self.assertEqual(set(summary['fixed_law']), set(ts.INTERVENTIONS))
        self.assertEqual(summary['methods']['redirect']['mean']['micro']['original_swap_joint4'], 2)
        fixed = summary['fixed_law']['redirect']['mean']
        self.assertEqual(fixed['micro']['original_swap_joint4'], 0)
        self.assertEqual(fixed['paired']['miss']['gain'], 1)
        self.assertEqual(fixed['paired']['false_contact']['gain'], 1)
        self.assertEqual(fixed['paired']['swap_reversed']['gain'], 1)
        self.assertEqual(changes['redirect_mean_fixed_law']['original_swap_both']['gain'], [2, 0])
        self.assertTrue(cases['redirect_mean_alarm'][0, 0])
        self.assertLess(cases['redirect_mean_fixed_law_risk'][0, 0], .5)
        self.assertEqual(details['ids'], [4, 7])
        json.dumps(summary, allow_nan=False)
        ts.wide_score.save_private(self.root, details, changes, cases)
