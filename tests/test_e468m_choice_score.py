"""Synthetic checks only. No frozen predictions or models required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import choice_score as sc


def fixture():
    y = np.zeros((6, 3), bool)
    y[0, 0] = True
    contact = np.zeros_like(y)
    contact[2, 0] = True
    group = np.repeat([0, 1], 3)
    panel = dict(y=y, contact=contact, group=group, eligible=group == 0,
                 component=group, parent=group, linked=group == 1, family=group+5,
                 swap=np.array([[0, 0, 1, 0], [0, 0, 2, 0]]), alt=np.array([[0, 0, 0, 1]]))
    before = np.zeros_like(y, np.int8)
    before[:3, 0] = 1
    before[3:] = -1
    ids = np.arange(3)
    panel['hy_pair'] = before
    mid = before[:3].copy()
    mid[:, 0] = 0
    recent = y[:3].astype(np.int8)
    recent[1, 0] = 1
    alt = dict(ids=ids, **{k: recent.copy() for k in sc.base.METHODS})
    old = sc.base.align(panel, alt, dict(ids=ids, hy_original=before[:3], hy_joint=mid))
    z = dict(ids=ids, **{k: y[:3].astype(np.int8) for k in sc.METHODS})
    z['rotate'][0, 0] = 0
    z['rotate'][1, 0] = 1
    z.update({k+'_ties': z[k].copy() for k in sc.METHODS})
    z['union_ties'] = recent.copy()
    return panel, old, z


class ChoiceScore(unittest.TestCase):
    def test_both_bounds_order_and_excluded_histories(self):
        panel, old, z = fixture()
        methods = sc.align(panel, old, z)
        self.assertEqual(len(methods), 15)
        self.assertTrue(all((x[3:] == -1).all() for x in methods.values()))
        z['mass'][2, 0] = 1  # M18 permits this, M21 does not.
        with self.assertRaisesRegex(ValueError, 'bounds mass'):
            sc.align(panel, old, z)
        z['mass'][2, 0] = 0
        old['m20'][0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'bounds rotate'):
            sc.align(panel, old, z)
        z['ids'] = z['ids'][::-1]
        with self.assertRaisesRegex(ValueError, 'order'):
            sc.align(panel, old, z)

    def test_secondary_bounds_and_reference(self):
        panel, old, z = fixture()
        z['mass_ties'][2, 0] = 1  # Above M21, within M18.
        methods = sc.align(panel, old, z)
        diff = sc.differences(panel, methods, sc.TIES)
        self.assertEqual(diff['mass_ties']['cases'], [[2, 0, 0, 'contact', 1, 0]])
        self.assertEqual(diff['rotate_ties']['cases'], [])
        for name, row, action, value in [('geometry_ties', 0, 0, 0), ('union_ties', 1, 0, 0),
                                          ('hy_ties', 1, 1, 1)]:
            z[name][row, action] = value
            with self.assertRaisesRegex(ValueError, 'bounds '+name):
                sc.align(panel, old, z)
            z[name][row, action] = 1-value

    def test_secondary_gate_flip_does_not_change_primary(self):
        sizes = [3]*13 + [3]*10 + [4] + [3]*27 + [4]*2
        group = np.repeat(np.arange(len(sizes)), sizes)
        y = np.zeros((162, 3), bool)
        y[13, 0] = True
        panel = dict(y=y, contact=np.zeros_like(y), eligible=np.ones(162, bool),
                     family=np.repeat([3, 5, 6], [39, 34, 89]), linked=np.arange(162) < 73,
                     group=group, parent=group, component=group,
                     swap=np.empty((0, 4), int), alt=np.empty((0, 4), int))
        methods = {k: y.astype(np.int8) for k in ('m21', 'nearest', *sc.METHODS, *sc.TIES)}
        methods.update(m18=np.ones_like(y, np.int8), m20=np.zeros_like(y, np.int8))
        methods['hy_ties'][73:] = 1
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'), patch.object(
                sc, 'inputs', return_value=({}, panel, methods, [])):
            sc.main(Path(tmp), None, None, None, None)
            result = json.loads((Path(tmp)/'done.json').read_bytes())
        self.assertTrue(result['passes'])
        self.assertFalse(result['gates']['hy_ties']['passes'])
        self.assertEqual(result['tie_sensitivity']['hy_ties']['gate_changes'], ['remote', 'passes'])
        self.assertEqual(result['results']['remote']['methods']['hy_ties']['values']['false_free'], 267)

    def test_differences_and_complete_units(self):
        panel, old, z = fixture()
        methods = sc.align(panel, old, z)
        values = sc.base.ts.measurements(panel, methods)
        result = sc.summarize(values, list(methods), panel['eligible'])
        rotate = result['methods']['rotate']['vs_hy']
        self.assertEqual(rotate['swap_both'], [0, 2])
        self.assertEqual(rotate['mixed_exact'], [0, 1])
        self.assertEqual(rotate['miss'], [0, 1])
        self.assertEqual(rotate['false_free'], [0, 1])
        self.assertEqual(result['methods']['hy']['vs_m21']['false_free'], [1, 0])
        self.assertEqual(result['methods']['hy']['vs_m20']['original_miss'], [1, 0])
        diffs = sc.differences(panel, methods)
        self.assertEqual(diffs['rotate']['components'], [0])
        self.assertEqual(diffs['rotate']['cases'], [[0, 0, 0, 'danger', 0, 1],
                                                   [1, 0, 0, 'free', 1, 0]])
        self.assertEqual(diffs['m18']['cases'][-1], [2, 0, 0, 'contact', 1, 0])

    def test_receipt_and_restorations(self):
        panel, old, z = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            model = out/'model'
            model.mkdir()
            np.savez(model/'cases.npz', **z)
            path = model/'done.json'
            path.write_text(json.dumps(dict(fit=sc.base.sc.fit.FROZEN, alt=sc.ALT,
                segment=sc.base.SEGMENT, methods=sc.METHODS,
                files={'cases.npz': sc.digest(model/'cases.npz')})))
            (out/'dependencies').write_text(f'{sc.digest(path)}  {path}\n')

            def prior(*args):
                return dict(model=sc.ALT, segment=sc.base.SEGMENT), panel, old

            with patch.object(sc.base, 'inputs', side_effect=prior):
                deps, _, _, changes = sc.inputs(out, model, None, None, None)
                self.assertEqual(deps['alt'], sc.ALT)
                self.assertIn('hy', changes[0]['restored'])
                self.assertEqual(changes[2]['restored'], [])
                (model/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'case hash'):
                    sc.inputs(out, model, None, None, None)
