import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import witness_pool_score as ws


def prediction(support):
    n, actions, size = support.shape
    fixed = np.full((n, actions), -5., np.float32)
    weight = np.full(n, 10.)
    bias = np.full(n, -5.)
    f = 1 / (1 + np.exp(-fixed.astype(float)))
    risk = f + (1-f) / (1 + np.exp(5.-10.*support.max(-1).astype(float)))
    return dict(support=support, fixed=fixed, source=np.zeros((n, size), np.float32),
                risk=risk.astype(np.float32), weight=weight, bias=bias)


class WitnessPoolScore(unittest.TestCase):
    def test_unknowns_survive_removal_and_empty_keeps_intercept(self):
        q = np.array([[[.8, .1, .2], [.9, .7, 0], [.9, .2, .8], [0, 0, 0]]], np.float32)
        row = prediction(q)
        truth = np.broadcast_to([1, 0, -1], q.shape)
        out = ws.audit(row, truth)
        self.assertTrue((out['empty'] > out['fixed']).all())
        np.testing.assert_array_equal(out['removed'] >= .5, [[False, True, True, False]])
        np.testing.assert_array_equal(out['separated'] >= .5, [[False, True, False, False]])
        decisive = (out['risk'] >= .5) & (out['only'] >= .5) & (out['removed'] < .5)
        np.testing.assert_array_equal(decisive, [[True, False, False, False]])

    def test_threshold_replay_independent_of_tolerance(self):
        q = np.zeros((1, 1, 4), np.float32)
        row = prediction(q)
        row['fixed'][:] = -30.
        row['bias'][:] = 0.
        row['risk'][:] = .4999999
        with self.assertRaisesRegex(ValueError, 'risk replay'):
            ws.audit(row, q)
        row['risk'][:] = .6
        with self.assertRaisesRegex(ValueError, 'risk replay'):
            ws.audit(row, q)

    def test_parent_and_fold_integrity(self):
        row = prediction(np.zeros((5, 1, 4), np.float32))
        ref = {k: v.copy() for k, v in row.items()}
        ref['valid'] = np.ones((5, 4), bool)
        fold = np.array([0, 1, 2, 3, 0])
        with patch.object(ws, 'SHAPE', (5, 1)), patch.object(ws, 'SIZE', 4):
            ws.validate(row, ref, 'median', fold)
            for key in ('source', 'fixed', 'support', 'weight', 'bias'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    edited = row[key].copy()
                    edited.flat[0] += .1
                    ws.validate({**row, key: edited}, ref, 'median', fold)
            ref['valid'][0, 0] = False
            row['support'][0, 0, 0] = .5
            with self.assertRaisesRegex(ValueError, 'location'):
                ws.validate(row, ref, 'action', fold)

    def test_archive_ensemble_and_pairs(self):
        code = np.array([[2, 0], [0, 0], [2, 0], [0, 0]])
        truth = np.full((4, 2, 4), -1, np.int8)
        truth[:, :, 0] = (code == 2)
        panel = dict(local=truth, aux=truth, code=code, fold=np.arange(4),
                     contact=np.zeros(code.shape, bool), component=np.repeat([1, 2], 2))
        pairs = {k: np.empty((0, 4), int) for k in ('same', 'reverse', 'release')}
        pairs['swap'] = np.array([[0, 0, 1, 0], [2, 0, 3, 0]])
        pairs['alt'] = np.array([[0, 0, 0, 1], [2, 0, 2, 1]])
        meta, old = dict(files={}), dict(files={})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for seed in ws.ms.SEEDS:
                for mode in ws.MODES:
                    q = np.zeros_like(truth, np.float32)
                    if mode == 'witness':
                        # The first two seeds miss, but mean probability exceeds one half.
                        q[::2, 0, 0] = .45 if seed != 6803 else 1.
                    row = prediction(q)
                    if mode == 'rank':
                        row['weight'][:] = 0.
                    key = f'hy_{mode}_{seed}.npz'
                    np.savez(folder/key, **row)
                    meta['files'][key] = ws.digest(folder/key)
                    if mode == 'median':
                        key = f'hy_{seed}.npz'
                        np.savez(folder/key, valid=np.ones((4, 4), bool), **row)
                        old['files'][key] = ws.digest(folder/key)
            with patch.object(ws, 'inputs', return_value=('pin', meta, old, panel, pairs)), \
                    patch.object(ws, 'SHAPE', (4, 2)), patch.object(ws, 'SIZE', 4), \
                    patch.object(ws, 'ARMS', ('hy',)), \
                    patch('builtins.print'):
                ws.main(folder, folder, None, None, None, None, folder)
            report = json.loads((folder/'done.json').read_bytes())
            ensemble = report['methods']['hy']['witness']
            self.assertEqual(ensemble['6801']['micro']['active_miss'], 2)
            self.assertEqual(ensemble['mean']['micro']['active_decisive'], 2)
            self.assertEqual(ensemble['mean']['micro']['swap_contrast_joint4'], 2)
            self.assertEqual(ensemble['mean']['macro']['alt_both'], 1.)
            self.assertEqual(report['denominators']['active_decisive']['n'], 2)
            control = report['exchanged']['hy']['witness']
            self.assertEqual(control['rank']['micro']['active_miss'], 2)
            self.assertEqual(control['rank']['micro']['physical_hit4'], 2)
            self.assertEqual(control['action']['micro']['active_decisive'], 2)
            gains = report['paired']['witness']['hy']['median']['mean']
            self.assertEqual(gains['active_miss']['gain'], 2)
            self.assertEqual(gains['physical_joint4']['gain'], 2)
            with np.load(folder/'cases.npz') as z:
                self.assertIn('hy_witness_6801_full_peak', z)
                self.assertIn('hy_witness_6801_weight', z)
                self.assertTrue((z['hy_median_mean_picks'] == -1).all())
                self.assertNotIn('hy_witness_mean_support', z)
