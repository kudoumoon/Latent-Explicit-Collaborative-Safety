"""CPU-only synthetic checks for the M18 attribution replay."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import transfer_cross as tc


def fixture(full=False):
    if full:
        event_family = np.repeat([3, 1, 2, 5, 6], [13, 11, 12, 13, 12])
        size = np.where(event_family == 2, 4, 3)
        family = np.repeat(event_family, size)
        group = np.repeat(np.arange(len(size)), size)
        comp = group.copy()
        comp[np.isin(group, [*range(13, 19), *range(24, 28), *range(36, 42)])] = 0
        y = np.zeros(tc.sc.ws.SHAPE, bool)
        y[np.unique(group, return_index=True)[1], 0] = True
    else:
        group = np.array([0, 1, 0, 1, 0, 1, 1])
        comp, family = group, group+2
        y = np.zeros((7, 3), bool)
        y[[0, 1, 6], 0] = True
    contact = np.zeros_like(y)
    contact[2, 1] = True
    action = np.zeros((*y.shape, 3))
    panel = dict(y=y, contact=contact, group=group, component=comp, parent=comp, asset=comp,
                 family=family, **tc.sc.ws.comparisons(action, y, group))
    if full:
        fold, linked, _ = tc.sc.ws.partition.design(panel)
        panel.update(fold=fold, linked=linked)
    ok = family != 1
    panel.update(eligible=ok, surface_available=ok.copy())
    z = {k: np.zeros_like(y, np.int8) for k in tc.sc.METHODS}
    for pred in z.values():
        pred[~ok] = -1
    z.update(eligible=ok, surface_available=ok.copy())
    for name in tc.FACES:
        z[name+'__hit'] = np.zeros((*y.shape, tc.SIZE), bool)
        z[name+'__available'] = ok.copy()
    z['geometry__available'][3] = False
    z['hy__hit'][1, 0, 0] = True
    z['hy__hit'][2, 1, -1] = True
    z['hy'][0, 0] = z['geometry'][6, 0] = 1
    for p in tc.POINTS:
        z[p+'_pair'] = z[p].copy()
        z[p+'_pair'][z[p+'__hit'].any(-1)] = 1
    return panel, z


@patch.object(tc, 'SIZE', 3)
class TransferCross(unittest.TestCase):
    def test_one_path_changes_and_component_gains(self):
        panel, z = fixture()
        crossed, face = tc.cross(z, z, panel['eligible'])
        self.assertEqual(len(crossed), 15)
        row = tc.report(panel, crossed, face, panel['eligible'])['full']
        self.assertEqual(row['methods']['hy_hy']['miss'], 1)
        self.assertEqual(row['methods']['hy_hy']['false_contact'], 1)
        self.assertEqual(row['methods']['hy_hy']['swap_both'], 4)
        self.assertEqual(row['methods']['geometry_hy']['swap_both'], 4)
        point = row['change_point']['hy_geometry_vs_geometry_geometry']
        self.assertEqual(point['miss'], [1, 1, 1, 1])
        self.assertEqual(point['swap_both'], [2, 2, 1, 1])
        changes = row['change_surface']['geometry_hy_vs_geometry_equal']
        self.assertEqual(changes['miss'], [1, 0, 1, 0])
        self.assertEqual(changes['false_contact'], [0, 1, 0, 1])

    def test_partial_four_way_event_loses_only_pairs_with_missing_endpoint(self):
        panel, z = fixture()
        z['hy'][3, 2] = z['hy_pair'][3, 2] = 1
        crossed, face = tc.cross(z, z, panel['eligible'])
        self.assertEqual(crossed['hy_geometry'][3, 2], 1)
        self.assertTrue((face['geometry'][3] == -1).all())
        row = tc.report(panel, crossed, face, panel['eligible'])
        self.assertEqual(row['unresolved']['geometry']['histories'], 1)
        self.assertEqual(row['unresolved']['equal']['histories'], 0)
        self.assertEqual(row['full']['denominators']['swap_both'], 6)
        self.assertEqual(row['common']['denominators']['swap_both'], 4)
        self.assertEqual(row['common']['denominators']['mixed_exact'], 1)
        self.assertEqual(row['common']['denominators']['group_exact'], 3)
        self.assertEqual(row['full']['methods']['hy_geometry']['false_free'], 1)
        self.assertEqual(row['common']['methods']['hy_geometry']['false_free'], 0)
        z['geometry__available'][:] = False
        crossed, face = tc.cross(z, z, panel['eligible'])
        empty = tc.report(panel, crossed, face, panel['eligible'])['common']
        self.assertEqual(empty['histories'], 0)
        self.assertEqual(sum(empty['denominators'].values()), 0)

    def test_invalid_surface_or_diagonal_rejected(self):
        panel, z = fixture()
        z['geometry__hit'][3, 1, 0] = True
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            tc.cross(z, z, panel['eligible'])
        z['geometry__hit'][3, 1, 0] = False
        z['hy_pair'][1, 0] = 0
        with self.assertRaisesRegex(ValueError, 'diagonal'):
            tc.cross(z, z, panel['eligible'])
        z['hy_pair'][1, 0] = 1
        z['equal__available'][3] = False
        with self.assertRaisesRegex(ValueError, 'equal-weight'):
            tc.cross(z, z, panel['eligible'])

    def test_receipts_case_alignment_and_saved_replay(self):
        panel, z = fixture(full=True)
        z['fold'] = panel['fold']
        original = {k: z[k] for k in tc.sc.METHODS}
        names = dict(original, **{k: z['fixed'] for k in tc.sc.OLD})
        values = tc.sc.measurements(panel, names)
        masks = tc.sc.ws.panels(panel)
        masks['remote_eligible'] = masks['remote'] & panel['eligible']
        panels = {k: dict(roster=tc.sc.roster(panel, masks[k]),
                          **tc.sc.summarize(values, list(names), masks[k])) for k in tc.PANELS}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fit, score = out/'fit', out/'score'
            fit.mkdir()
            score.mkdir()
            np.savez(fit/'cases.npz', **z)
            np.savez(score/'cases.npz', **panel, **original)

            def receipt(path, **meta):
                meta.update(data=tc.sc.ws.wide.DATA, group=tc.sc.ws.wide.GROUP,
                            files={'cases.npz': tc.digest(path/'cases.npz')})
                (path/'done.json').write_text(json.dumps(meta))
                return tc.digest(path/'done.json')

            key = receipt(fit, methods=tc.sc.METHODS)

            def bind(pin):
                ref = receipt(score, fit=pin, prior=tc.sc.PRIOR, target=tc.sc.ws.TARGET,
                              panels=panels)
                (out/'dependencies').write_text(
                    f"{key}  {fit/'done.json'}\n{ref}  {score/'done.json'}\n")

            bind(key)
            with patch('builtins.print'):
                tc.main(out, fit, score)
            row = json.loads((out/'done.json').read_text())
            self.assertEqual(row['panels']['remote_eligible']['full']['histories'], 89)
            with np.load(out/'cases.npz') as f:
                self.assertTrue((f['hy_equal'][panel['family'] == 1] == -1).all())
            bind('different')
            with self.assertRaisesRegex(ValueError, 'lineage'):
                tc.inputs(out, fit, score)
            bind(key)
            (score/'cases.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hashes'):
                tc.inputs(out, fit, score)
            original['hy'][0, 0] = 0
            np.savez(score/'cases.npz', **panel, **original)
            bind(key)
            with self.assertRaisesRegex(ValueError, 'alignment'):
                tc.inputs(out, fit, score)


if __name__ == '__main__':
    unittest.main()
