"""Synthetic CPU checks for M23. No production files or inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import pipeline_score as sc


def fixture(full=False):
    if full:
        size = [3]*13 + [3]*10 + [4] + [3]*27 + [4]*2 + [3]*11
        group = np.repeat(np.arange(len(size)), size)
        family = np.repeat([3, 5, 6, 1], [39, 34, 89, 33])
        linked = np.arange(195) < 73
        y = np.zeros((195, 34), bool)
        y[13, 0] = True
    else:
        group = np.array([0, 1, 0, 1, 0, 1, 1])
        family, linked = group+2, group == 1
        y = np.zeros((7, 4), bool)
        y[[0, 1, 6], 0] = True
    ok = family != 1
    ids = np.flatnonzero(ok)
    contact = np.zeros_like(y)
    contact[2, 0] = True
    panel = dict(group=group, parent=group, component=group, asset=group, y=y,
                 contact=contact, eligible=ok, family=family, linked=linked,
                 swap=np.empty((0, 4), int), alt=np.empty((0, 4), int))
    if not full:
        panel.update(sc.base.ts.ws.comparisons(np.zeros((*y.shape, 3)), y, group))
    z, old = dict(ids=ids), dict(ids=ids)
    for a in sc.ARMS:
        before = np.ones_like(y, np.int8)
        before[~ok] = -1
        panel[a+'_pair'] = before
        old[a+'_original'] = before[ids]
        old[a+'_joint'] = np.zeros_like(before[ids])
        z[a] = y[ids].astype(np.int8)
        if a == 'geometry':
            z[a][0, 0] = 0
            z[a][2, 0] = 1
            old['geometry_joint'][2, 0] = 1
            panel['geometry_pair'][4, 0] = old['geometry_original'][4, 0] = 0
        z[a+'_ties'] = z[a].copy()
    if full:
        z['hy_ties'][73:] = 1
    ref = {k: z[k].copy() for k in ('ids', 'hy', 'hy_ties')}
    return panel, z, old, ref


class PipelineScore(unittest.TestCase):
    def test_own_arm_and_component_cases(self):
        panel, z, old, ref = fixture()
        methods = sc.align(panel, z, old, ref)
        v, changes = sc.paired_units(panel, methods)
        row = sc.summarize(v, changes, list(methods), panel['eligible'])
        key = 'hy_vs_geometry'
        self.assertEqual(row['denominators']['swap_both'], 6)
        self.assertEqual(row['paired'][key]['swap_both'], [2, 0])
        self.assertEqual(row['by_component'][key]['mixed_exact'], [[0, 1, 0]])
        self.assertEqual(row['methods']['geometry']['vs_m18']['false_contact'], [0, 0])
        self.assertEqual(row['methods']['hy']['vs_m18']['false_contact'], [1, 0])
        self.assertEqual(row['methods']['geometry']['vs_m20']['false_contact'], [0, 0])
        cases = sc.cases(changes)[key]
        self.assertEqual(cases['original_miss']['gain'], [[0, 0, 0]])
        self.assertEqual(cases['original_false_contact']['gain'], [[0, 2, 0]])
        self.assertEqual(cases['mixed_exact']['gain'], [[0, 0, 0]])
        self.assertEqual(cases['swap_both']['gain'], [[0, 0, 0, 2, 0], [0, 0, 0, 4, 0]])

    def test_wrong_arm_bounds_and_reference_blocked(self):
        panel, z, old, ref = fixture()
        z['geometry'][2, 0] = 0
        with self.assertRaisesRegex(ValueError, 'bounds geometry'):
            sc.align(panel, z, old, ref)
        z['geometry'][2, 0] = 1
        z['geometry_ties'][4, 0] = 1
        with self.assertRaisesRegex(ValueError, 'bounds geometry_m18'):
            sc.align(panel, z, old, ref)
        z['geometry_ties'][4, 0] = 0
        ref['hy_ties'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'M22 replay'):
            sc.align(panel, z, old, ref)
        z['ids'] = z['ids'][::-1]
        with self.assertRaisesRegex(ValueError, 'history order'):
            sc.align(panel, z, old, ref)

    def test_synthetic_receipts_and_intersection_gate(self):
        panel, z, old, ref = fixture(full=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = [out/k for k in ('model', 'prior', 'segment', 'reference')]
            model, prior, segment, reference = paths

            def receipt(path, rows, **meta):
                path.mkdir()
                np.savez(path/'cases.npz', **rows)
                meta.update(fit=sc.base.sc.fit.FROZEN, files={'cases.npz': sc.digest(path/'cases.npz')})
                (path/'done.json').write_text(json.dumps(meta))
                return sc.digest(path/'done.json')

            p = receipt(prior, panel)
            s = receipt(segment, old)
            r = receipt(reference, ref, segment=s)
            receipt(model, z, segment=s, reference=r, arms=sc.ARMS)
            (out/'dependencies').write_text(''.join(
                f"{sc.digest(d/'done.json')}  {d/'done.json'}\n" for d in paths))
            with patch.object(sc.base.sc, 'PRIOR', p), patch.object(sc.base, 'SEGMENT', s), \
                    patch.object(sc, 'REFERENCE', r), patch('builtins.print'):
                sc.main(out, *paths)
                result = json.loads((out/'done.json').read_bytes())
                self.assertEqual(set(result['gates']), {'hy', 'hy_ties'})
                self.assertTrue(result['gates']['hy']['passes'])
                self.assertFalse(result['gates']['hy_ties']['passes'])
                self.assertFalse(result['hy_both'])
                self.assertEqual(result['results']['remote']['histories'], 89)
                self.assertEqual(result['results']['all']['denominators']['miss'], 1)
                self.assertEqual(result['known_13_0']['hy'], 1)
                self.assertEqual(result['results']['remote_F2']['histories'], 0)
                (segment/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'case hashes'):
                    sc.inputs(out, *paths)
