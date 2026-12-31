"""M26 offline event comparisons on synthetic observations only."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import relative_events as ev


def fixture():
    shape = ev.judge.SHAPE
    ids = np.arange(shape[0])
    group = np.repeat(np.arange(50), [3]*38 + [4]*12)
    fold = group % 4
    fixed, active, contact = (np.zeros(shape, bool) for _ in range(3))
    active[[0, 3, 9], 0] = True
    contact[[1, 10], 0] = True
    # Exclude the entire action, including 0 vs 1, because row 2 hits fixed.
    active[0, 2] = fixed[2, 2] = True
    active[114:116, 3] = True
    hy, geo = (np.zeros(shape, np.int8) for _ in range(2))
    hy[[1, 3, 9], 0] = 1
    geo[0, 0] = 1
    owners = dict(ids=ids, fold=fold, linked=(group == 0), component=group, y=fixed | active,
                  contact=contact, fixed_block=fixed, active_block=active, quiet=(hy | geo) == 0)
    model = dict(ids=ids, hy=hy, geometry=geo, hy_risk=np.zeros(shape), geometry_risk=geo*0.6)
    action = np.zeros((*shape, 3))
    action[..., 0] = np.arange(shape[1])
    fit = dict(ids=ids, group=group, fold=fold, action=action, length=np.linalg.norm(action, axis=-1))
    for t in ev.TARGETS:
        for method in ev.METHODS:
            fit[t+'_'+method] = np.zeros(shape)
    fit['active_rel_hy'][[1, 3, 10, 12], 0] = [1., 2., 3., .5]
    fit['active_rel_hy'][114, 3] = -1.
    fit['any_rel_hy'] = owners['y'].astype(float)
    return fit, owners, model


class RelativeEvents(unittest.TestCase):
    def test_event_action_truth_and_all_legal_endpoints(self):
        result = ev.report(*fixture())
        pairs = result['panels']['all']['pairs']
        clean = pairs['no_fixed']
        self.assertEqual([clean[k] for k in ('n', 'events', 'event_actions', 'legal_contact')],
                         [10, 4, 4, 2])
        self.assertEqual(clean['methods']['active_rel_hy'], dict(win=2, loss=4, tie=4))
        self.assertEqual(clean['methods']['any_rel_hy'], dict(win=10, loss=0, tie=0))
        self.assertEqual(clean['methods']['m23_hy_risk']['tie'], 10)
        self.assertEqual(pairs['no_fixed_original']['n'], 6)
        self.assertEqual(pairs['all_danger']['n'], 12)
        self.assertEqual(pairs['all_active']['n'], 11)
        self.assertEqual(result['panels']['remote']['pairs']['no_fixed']['n'], 8)
        self.assertEqual([x['history'] for x in result['known']], [9, 10, 11])
        self.assertEqual(result['first_original_loss']['legal']['history'], 1)
        self.assertEqual(result['first_original_miss']['history'], 0)
        self.assertTrue(result['known'][0]['actual']['m23_hy'])
        self.assertFalse(result['known'][0]['ranked']['active_rel_hy'])

    def test_original_quota_and_global_tie_order(self):
        fit, owners, model = fixture()
        result = ev.report(fit, owners, model)
        tables = result['panels']
        row = tables['all']['original']
        self.assertEqual(row['actual']['m23_hy'],
                         dict(alarms=3, hit=2, miss=1, false_free=0, false_contact=1))
        self.assertEqual(row['ranked']['active_rel_hy'],
                         dict(alarms=3, hit=1, miss=2, false_free=0, false_contact=2,
                              hit_range=[1, 1]))
        self.assertEqual(row['ranked']['m23_hy_risk']['hit_range'], [0, 3])
        self.assertEqual(tables['remote_fold0']['original']['ranked']['active_rel_hy']['alarms'], 0)
        self.assertEqual(result['selected_ids']['active_rel_hy'], [1, 3, 10])
        expected = []
        for k in ev.judge.FOLDS:
            def key(i):
                return sha256(f'm26:{i}:0'.encode()).digest()
            n = tables['fold'+str(k)]['original']['actual']['m23_hy']['alarms']
            expected += sorted(np.flatnonzero(fit['fold'] == k), key=key)[:n]
            self.assertTrue(all(v['alarms'] == n for v in
                                tables['fold'+str(k)]['original']['ranked'].values()))
        for name in ('active_hy', 'any_shifted', 'm23_hy_risk'):
            self.assertEqual(result['selected_ids'][name], sorted(expected))

    def test_order_shape_and_leak_guards(self):
        f, o, m = fixture()
        changed = f['action'].copy()
        changed[0, 3] *= -1.
        for table, key, value, error in (
                (m, 'ids', m['ids'][::-1], 'M23 order'), (m, 'hy', m['geometry'], 'M23 quiet'),
                (f, 'group', f['group'].astype(float), 'event ids'),
                (f, 'action', changed, 'event size'), (o, 'component', o['component']+o['ids'], 'event'),
                (f, 'any_hy', np.full(ev.judge.SHAPE, np.nan), 'OOF')):
            with self.subTest(key=key), patch.dict(table, {key: value}):
                with self.assertRaisesRegex(ValueError, error):
                    ev.report(f, o, m)

    def test_receipts_and_no_overwrite(self):
        f, o, m = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pins = {}
            for name, rows in [('model', m), ('owners', o), ('fit', f)]:
                folder = out/name
                folder.mkdir()
                np.savez(folder/'cases.npz', **rows)
                meta = dict(files={'cases.npz': ev.digest(folder/'cases.npz')})
                if name == 'owners':
                    meta.update(data=ev.judge.wide.DATA, model=pins['model'])
                if name == 'fit':
                    meta.update(data=ev.judge.wide.DATA, owners=pins['owners'], methods=ev.METHODS)
                (folder/'done.json').write_text(json.dumps(meta))
                pins[name] = ev.digest(folder/'done.json')
            (out/'dependencies').write_text(''.join(
                f"{pin}  {out/name/'done.json'}\n" for name, pin in pins.items()))
            args = (out, out/'fit', out/'owners', out/'model')
            with patch.object(ev.judge, 'OWNERS', pins['owners']), patch.object(ev, 'MODEL', pins['model']):
                ev.main(*args)
                self.assertEqual(json.loads((out/'done.json').read_bytes())['model'], pins['model'])
                with self.assertRaises(FileExistsError):
                    ev.main(*args)
                (out/'model'/'cases.npz').write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'M23 cases hash'):
                    ev.main(*args)


if __name__ == '__main__':
    unittest.main()
