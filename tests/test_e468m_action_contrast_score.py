"""Synthetic, independent audits of M42 scoring; no research data are read."""
from contextlib import ExitStack, contextmanager
from itertools import combinations, product
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import action_contrast_score as s


def fixture():
    bank = np.zeros((34, 3))
    for k in range(16):
        bank[2+2*k, 0] = (k+1)*.1
        bank[3+2*k, 0] = -(k+1)*.1
    mask = np.array([[True, False, True]]*3 + [[False, True, False]]*3)
    return mask, np.repeat(bank[None], 6, axis=0), np.array([7]*3+[9]*3)


class Contrasts(unittest.TestCase):
    def test_pair_grid_independent_enumeration(self):
        mask, action, component = fixture()
        expected = []
        for start in (0, 3):
            for i, j in combinations(range(start, start+3), 2):
                for site in range(3):
                    if mask[start, site]:
                        expected.extend((i, j, site, 2+2*k, 3+2*k) for k in range(16))
        actual = s.grid(mask, action, component)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(actual), 144)
        self.assertTrue((actual[:, 3:] >= 2).all())
        self.assertEqual(len(set(map(tuple, actual))), len(actual))

    def test_reject_unmatched_histories(self):
        for field in range(3):
            args = list(fixture())
            if field == 0:
                args[0][1, 1] = True
            elif field == 1:
                args[1][1, 2, 0] += .01
            else:
                args[2][1] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.grid(*args)
        mask, action, comp = fixture()
        action[:, 3, 0] = action[:, 2, 0]
        with self.assertRaises(ValueError):
            s.grid(mask, action, comp)

    def test_raw_difference_and_interval_extrema(self):
        rows = s.grid(*fixture())
        rng = np.random.default_rng(42)
        lower = rng.normal(size=(6, 34, 3))
        upper = lower+rng.uniform(.01, .3, lower.shape)
        pred = rng.normal(size=lower.shape)
        point, lo, hi = [], [], []
        for i, j, site, a, b in rows:
            keys = [(i, a, site), (j, a, site), (i, b, site), (j, b, site)]
            values = []
            for endpoints in product((0, 1), repeat=4):
                q = [(lower, upper)[end][key] for key, end in zip(keys, endpoints)]
                values.append(q[0]-q[1]-q[2]+q[3])
            q = [pred[key] for key in keys]
            point.append(q[0]-q[1]-q[2]+q[3])
            lo.append(min(values))
            hi.append(max(values))
        np.testing.assert_allclose(s.difference(rows, pred), point)
        np.testing.assert_allclose(s.difference(rows, lower, upper), lo)
        np.testing.assert_allclose(s.difference(rows, upper, lower), hi)
        one = np.zeros((2, 34, 1))
        one[0, 2, 0], one[1, 2, 0], one[0, 3, 0], one[1, 3, 0] = .8, .1, .2, .05
        self.assertAlmostEqual(s.difference(np.array([[0, 1, 0, 2, 3]]), one)[0], .55)

    def test_summary_keeps_ambiguous_and_ties_in_mm(self):
        pred = np.array([.004, 0., -.003, .006, 0.])
        lo = np.array([.001, -.004, .001, -.002, 0.])
        hi = np.array([.002, -.002, .002, .002, .003])
        got = s.summary(pred, lo, hi, np.array([1, 1, 1, 2, 2]))
        self.assertEqual((got['n'], got['sign_n'], got['ambiguous']), (5, 3, 2))
        self.assertEqual((got['correct'], got['ties'], got['wrong'], got['pred_zero']), (1, 1, 1, 2))
        self.assertAlmostEqual(got['mae_mm'], 12/5)
        self.assertAlmostEqual(got['zero_mae_mm'], 4/5)
        self.assertAlmostEqual(got['macro_mm'], ((8/3)+2)/2)
        self.assertAlmostEqual(got['macro_zero_mm'], (4/3)/2)
        with self.assertRaises(ValueError):
            s.summary(pred, hi, lo, np.ones(5))

    def test_same_action_pair_outcomes_and_ranking(self):
        owner = dict(ids=np.arange(4), linked=np.array([True, True, False, False]),
                     component=np.array([1, 1, 2, 2]),
                     y=np.zeros((4, 34), bool), contact=np.zeros((4, 34), bool))
        owner['y'][0, 0] = owner['y'][2, 2] = True
        owner['contact'][3, 2] = True
        pairs = np.array([[0, 1, 0], [2, 3, 2]])
        base = np.zeros((4, 34), bool)
        base[0, 0] = True
        pred = base.copy()
        pred[2, 2] = pred[3, 2] = True
        risk = pred.astype(float)
        got = s.paired(pred, risk, base, pairs, owner)
        all_rows = got['result']['all_all']
        self.assertEqual((all_rows['pairs'], all_rows['both'], all_rows['both_alert']), (2, 1, 1))
        self.assertEqual((all_rows['rank_right'], all_rows['rank_ties']), (1, 1))
        self.assertEqual(got['result']['remote_all']['both_alert'], 1)
        self.assertEqual(got['pair_changes'], [])
        pred[3, 2] = False
        got = s.paired(pred, risk, base, pairs, owner)
        self.assertEqual(got['pair_changes'], [[2, 3, 2, 1, 2]])

    def test_joint_weights_and_fold_replay(self):
        fold = np.arange(42)//3 % 4
        with tempfile.TemporaryDirectory() as root:
            folders = [Path(root)/name for name in ('new', 'old')]
            for folder in folders:
                folder.mkdir()
                files = {}
                for k in range(4):
                    fields = dict(tr=np.flatnonzero(fold[:39] != k),
                                  te=np.flatnonzero(fold[:39] == k),
                                  inference=np.flatnonzero(fold == k))
                    fields.update({arm+'_joint': np.zeros(17) for arm in s.ARMS})
                    name = f'weights_{k}.npz'
                    np.savez(folder/name, **fields)
                    files[name] = s.digest(folder/name)
                (folder/'done.json').write_text(json.dumps(dict(files=files)))
            s.verify_weights(*folders, fold)
            with self.assertRaises(ValueError):
                s.verify_weights(*folders, (fold+1) % 4)
            (folders[0]/'weights_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                s.verify_weights(*folders, fold)

    def test_prediction_archive_precedes_truth_loading(self):
        # Exercise orchestration with inert stand-ins; any truth opening before
        # the exclusive prediction archive is written fails immediately.
        args = [Path(name) for name in ('out', 'fit', 'oldfit', 'oldscore', 'data',
                'reference', 'density', 'site', 'clock', 'owner', 'model', 'swaps')]
        paths = dict(zip(('out', 'fit', 'oldfit', 'oldscore', 'data', 'reference',
                         'density', 'site', 'clock', 'owner', 'model', 'swaps'), args))
        ac = ModuleType('experiments.E4_68M_relations.action_contrast')
        ac.__file__, ac.OLDFIT, ac.OLDSCORE = 'trainer.py', 'oldfit-pin', 'oldscore-pin'
        meta = dict(script='hash', oldfit=ac.OLDFIT, fit=s.sc.al.c.ir.PINS['fit'],
                    prior=s.sc.al.transfer.PINS['density'], site=s.sc.al.c.SITE,
                    clock=s.sc.al.CLOCK, files={'sites.npz': 'hash', 'material.npz': 'hash'})
        events = []
        truth = {paths[k] for k in ('owner', 'model', 'swaps')}

        @contextmanager
        def load(out, folder, pin):
            if folder in truth:
                self.assertIn('predictions.npz', events)
                events.append('truth')
            yield {}

        @contextmanager
        def np_load(path):
            self.assertIn('predictions.npz', events)
            yield {'component': np.array([1])}

        def save(out, name, **arrays):
            if name == 'predictions.npz':
                self.assertNotIn('truth', events)
                self.assertEqual(set(arrays), {'prediction'})
            events.append(name)
            return name+'-hash'

        def predict(*unused):
            self.assertNotIn('truth', events)
            return {'prediction': np.array([1.])}, np.zeros((1, 3))

        pins = {paths['site']: s.sc.al.c.SITE, paths['clock']: s.sc.al.CLOCK}
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {ac.__name__: ac}))
            package = sys.modules['experiments.E4_68M_relations']
            stack.enter_context(patch.object(package, 'action_contrast', ac, create=True))
            for obj, name, value in [
                (s, 'pinned', lambda out, folder: pins.get(folder, 'fit-pin')),
                (s, 'digest', lambda path: 'hash'), (s, 'load', load),
                (s, 'predict', predict), (s, 'save', save), (s.np, 'load', np_load),
                (s.cs, 'evaluate', lambda *a: {}), (s, 'changes', lambda *a: {}),
                (s, 'locations', lambda *a: {}), (s, 'interactions', lambda *a: {}),
                (Path, 'read_bytes', lambda path: json.dumps(meta).encode()),
            ]:
                stack.enter_context(patch.object(obj, name, value))
            sealed = stack.enter_context(patch.object(s, 'seal'))
            s.main(*args)
        self.assertEqual(events, ['predictions.npz', 'truth', 'truth', 'truth', 'cases.npz'])
        self.assertEqual(sealed.call_args.kwargs['files']['predictions.npz'], 'predictions.npz-hash')


if __name__ == '__main__':
    unittest.main()
