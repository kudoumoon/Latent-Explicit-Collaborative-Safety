"""Synthetic CPU checks for M18. No model fitting or archive access."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import transfer_score as sc


def predictions(labels):
    eligible = labels['family'] != 1
    quiet = np.zeros_like(labels['y'], dtype=np.int8)
    quiet[~eligible] = -1
    return dict(fold=labels['fold'], eligible=eligible, surface_available=eligible.copy(),
                **{k: quiet.copy() for k in sc.METHODS})


def fixture():
    group = np.array([0, 1, 0, 1, 0, 1, 1])
    y = np.zeros((7, 4), bool)
    y[[0, 1, 6], 0] = True
    y[:, 2] = True
    contact = np.zeros_like(y)
    contact[2, 0] = contact[5, 1] = True
    action = np.tile([[1., 0, 0], [0., 0, 0], [1., 0, 0], [-1., 0, 0]], (7, 1, 1))
    labels = dict(group=group, component=group, parent=group, family=group+2,
                  fold=group, y=y, contact=contact)
    z = predictions(labels)
    methods, eligible, face = sc.validate(z, labels)
    methods.update({k: z['fixed'].copy() for k in sc.OLD})
    panel = dict(**labels, **sc.ws.comparisons(action, y, group),
                 eligible=eligible, surface_available=face)
    return panel, methods


def score(panel, methods):
    return sc.summarize(sc.measurements(panel, methods), list(methods),
                        np.ones(len(panel['group']), bool))


class TransferScore(unittest.TestCase):
    def test_interleaved_events_complete_units_and_stable_errors(self):
        panel, methods = fixture()
        methods['hy_pair'][:] = panel['y']
        methods['hy_pair'][5, 1] = methods['hy_pair'][2, 0] = 1
        result = score(panel, methods)
        m = result['methods']['hy_pair']
        n = result['denominators']
        self.assertEqual([n[k] for k in ('triple_exact', 'quad_exact', 'mixed_exact',
                         'swap_both', 'alt_both')], [4, 4, 2, 6, 7])
        self.assertEqual([m[k] for k in ('triple_exact', 'quad_exact', 'mixed_exact',
                         'swap_both', 'alt_both')], [3, 3, 1, 5, 7])
        self.assertEqual(m['original_exact'], 1)
        self.assertEqual(m['original_false_contact'], 1)
        self.assertEqual(m['false_contact'], 2)
        self.assertEqual(m['false_free'], 0)
        self.assertEqual(m['stable_error'], 1)
        self.assertEqual(m['stable_false_alarm'], 1)
        self.assertEqual(m['stable_flip'], 1)
        p = result['paired']['hy_pair_vs_hy']
        self.assertEqual(p['miss'], [10, 0, 10])
        self.assertEqual(p['stable_error'], [2, 1, 6])
        self.assertEqual(p['false_contact'], [0, 2, 2])
        self.assertEqual(p['swap_both'], [5, 0, 6])

    def test_unobserved_endpoint_is_neither_correct_nor_repaired(self):
        panel, methods = fixture()
        for name in ('hy', 'hy_pair'):
            methods[name][:] = panel['y']
        methods['hy'][3, 0] = 1
        methods['equal_surface'][:] = panel['y']
        methods['equal_surface'][3, :] = -1
        methods['equal_surface'][5, 0] = 1
        result = score(panel, methods)
        m = result['methods']['equal_surface']
        self.assertEqual(m['missing']['swap_both'], 2)
        self.assertEqual(m['missing']['quad_exact'], 4)
        self.assertEqual(m['miss'], 0)
        self.assertEqual(m['missing']['miss'], 1)
        self.assertEqual(m['false_free'], 1)
        p = result['paired']['hy_pair_vs_equal_surface']
        self.assertEqual(p['mixed_exact'], [0, 0, 1])
        self.assertEqual(p['swap_both'], [2, 0, 4])
        self.assertEqual(p['miss'], [0, 0, 9])
        self.assertEqual(p['false_free'], [1, 0, 13])
        panel['component'] = np.arange(7)
        with self.assertRaisesRegex(ValueError, 'split event'):
            score(panel, methods)

    def test_unavailable_camera_and_preserved_fixed_alarm(self):
        panel, _ = fixture()
        panel['family'][0] = 1
        z = predictions(panel)
        z['surface_available'][1] = False
        z['equal_surface'][1] = -1
        for k in sc.METHODS:
            z[k][1, 2] = 1
        sc.validate(z, panel)
        z['equal_surface'][1, 3] = 0
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            sc.validate(z, panel)
        z['equal_surface'][1, 3] = -1
        z['hy_pair'][1, 2] = 0
        with self.assertRaisesRegex(ValueError, 'suppressed'):
            sc.validate(z, panel)
        z['hy_pair'][1, 2] = 1
        z['hy'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            sc.validate(z, panel)

    def test_synthetic_full_panel_with_m3_and_receipts(self):
        family = np.repeat([3, 1, 2, 5, 6], [39, 33, 48, 39, 36])
        size = np.where(np.repeat([3, 1, 2, 5, 6], [13, 11, 12, 13, 12]) == 2, 4, 3)
        group = np.repeat(np.arange(61), size)
        component = group.copy()
        component[np.isin(group, [*range(13, 19), *range(24, 28), *range(36, 42)])] = 0
        linked = component < 13
        y = np.zeros(sc.ws.SHAPE, bool)
        y[:, 0] = True
        action = np.zeros((*y.shape, 3))
        labels = dict(y=y, contact=np.zeros_like(y), fold=component % 4, family=family,
                      group=group, component=component, parent=group, linked=linked, asset=group)
        z = predictions(labels)
        pairs = sc.ws.comparisons(action, y, group)
        risk = np.where(y, .5, .499)
        old = {k+'_mean_risk': risk for k in sc.OLD.values()}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fit, prior = out/'fit', out/'prior'
            fit.mkdir()
            prior.mkdir()
            np.savez(fit/'cases.npz', **z)
            np.savez(prior/'cases.npz', **labels, **pairs, **old)

            def receipt(path, **meta):
                meta['files'] = {'cases.npz': sc.digest(path/'cases.npz')}
                (path/'done.json').write_text(json.dumps(meta))
                return sc.digest(path/'done.json')

            key = receipt(fit, methods=sc.METHODS, data=sc.ws.wide.DATA, group=sc.ws.wide.GROUP)
            stats = dict(mean=dict(all=dict(micro=dict(miss=0))))
            ref = receipt(prior, roster=['all'], denominators=dict(all=dict(miss=dict(n=195))),
                          scores=dict(bound=dict(core=stats, all=stats), geometry=dict(core=stats)))
            (out/'dependencies').write_text(
                f"{key}  {fit/'done.json'}\n{ref}  {prior/'done.json'}\n")
            args = (out, fit, None, None, None, prior)
            with patch.object(sc, 'PRIOR', ref), patch.object(sc.ws, 'inputs',
                    return_value=(action, labels, None, None)), patch('builtins.print'):
                sc.main(*args)
                result = json.loads((out/'done.json').read_bytes())
                panels = result['panels']
                self.assertEqual(panels['remote']['roster']['eligible'], 89)
                self.assertEqual(panels['F1']['methods']['hy']['missing']['miss'], 33)
                self.assertEqual(panels['F1']['methods']['m3_hy_core']['missing']['miss'], 0)
                self.assertEqual(panels['all']['paired']['hy_pair_vs_m3_hy_core']['miss'],
                                 [0, 162, 162])
                self.assertEqual(panels['remote_eligible']['denominators']['miss'], 89)
                self.assertEqual(panels['all']['denominators']['quad_exact'], 12*34)
                self.assertEqual(panels['all']['denominators']['triple_exact'], 49*34)
                self.assertEqual(panels['F1']['paired']['hy_pair_vs_m3_hy_all']['miss'], [0, 0, 0])
                with gzip.open(out/'components.json.gz') as f:
                    archive = json.load(f)
                self.assertEqual(len(archive['components']['parent']), 61)
                with np.load(out/'cases.npz') as f:
                    self.assertTrue(np.array_equal(f['m3_hy_core'], y))
                    self.assertTrue((f['geometry'][family == 1] == -1).all())
                (prior/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hashes'):
                    sc.inputs(*args)


if __name__ == '__main__':
    unittest.main()
