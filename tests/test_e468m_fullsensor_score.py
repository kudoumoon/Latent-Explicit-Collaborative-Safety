"""M24 synthetic CPU checks. No sensor archive, fitting or recorded predictions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import fullsensor_score as sc


def fixture():
    family = np.array([3, 1, 2, 3, 2, 3, 2])
    group = np.array([0, 9, 1, 0, 1, 0, 1])
    ids = np.flatnonzero(family != 1)
    y = np.zeros((7, 34), bool)
    y[ids, 2] = y[0, 0] = y[2, 3] = True
    contact = np.zeros_like(y)
    contact[3, 0] = True
    panel = dict(family=family, eligible=family != 1, linked=family == 3, group=group,
                 component=group, y=y, contact=contact)
    fit, model = {}, dict(ids=ids.copy())
    for arm, h in [('hy', 4), ('geometry', 6)]:
        pred = np.zeros_like(y, dtype=np.int8)
        pred[h, 2] = 1
        model[arm] = pred[ids]
        fit[arm+'_pair'] = pred
        fit[arm+'__hit'] = np.zeros((*y.shape, 2), bool)
        for seed in (6801, 6802, 6803):
            hits = np.zeros((*y.shape, 2), bool)
            hits[2, 3, 1] = arm == 'hy'
            fit[f'{arm}_{seed}_hit'] = hits
    sparse = np.zeros((len(ids), 49, 34), bool)
    sparse[0, 23, 2] = True
    dense = sparse.copy()
    dense[0, 48, 2] = dense[1, 24, 2] = dense[1, 23, 3] = dense[2, 24, 0] = True
    dense[3, 44, 2] = dense[4, 47, 8] = dense[5, 23, 1] = True
    return dict(ids=ids, dense=dense, sparse=sparse), model, fit, panel


def summary(args):
    panel = args[-1]
    ids, _, sparse, *rest = sc.align(*args)
    core = panel['family'][ids] == 3
    masks = dict(all=np.ones(len(ids), bool), remote=~core, core=core, related=np.zeros_like(core))
    return sc.replay(masks, sparse, *rest)


def pins(args):
    return {k: sc.fingerprint(v) for k, v in summary(args).items()}


class FullSensorScore(unittest.TestCase):
    def test_common_misses_timing_and_cost(self):
        args = fixture()
        old = summary(args)
        base = old['common_support']['all']
        self.assertEqual([base[k] for k in ('miss', 'persistent', 'flip', 'no_point',
                          'original_miss', 'hy_point', 'geometry_point')], [6, 4, 2, 5, 1, 1, 0])
        self.assertEqual(old['full_coverage']['all']['danger']['early_only'],
                         dict(count=1, no_motion_hit=1))
        with patch.object(sc, 'REPLAY', pins(args)):
            result = sc.report(*args)
        all_rows = result['panels']['all']
        self.assertEqual(result['columns'], ['total', 'sparse_full', 'dense_last', 'dense_recent',
                                              'dense_full', 'added', 'none'])
        self.assertEqual(all_rows['total']['danger'], [8, 1, 1, 3, 4, 3, 4])
        self.assertEqual(all_rows['quiet']['danger'], [6, 1, 1, 2, 3, 2, 3])
        self.assertEqual(all_rows['quiet_uncovered']['danger'], [4, 0, 0, 1, 1, 1, 3])
        self.assertEqual(all_rows['quiet']['free'], [195, 0, 0, 1, 2, 2, 193])
        self.assertEqual(all_rows['quiet']['contact'], [1, 0, 0, 1, 1, 1, 0])
        self.assertEqual(result['panels']['remote_F2']['quiet']['flip'][0], 1)
        self.assertEqual(result['by_component']['0']['quiet']['persistent'][0], 3)
        self.assertEqual([result['by_role'][k]['quiet']['danger'][0]
                          for k in ('original', 'stop', 'extension')], [1, 0, 5])
        self.assertEqual(result['by_role']['stop']['quiet']['free'][5], 1)
        cases = {(h, a): v for h, a, *v in result['cases']}
        self.assertEqual(len(cases), 9)
        self.assertEqual(cases[0, 2][-2:], [23, 48])
        self.assertEqual(cases[2, 3], [1, 2, 0, 1, 0, 1, -1, 23])
        self.assertEqual(cases[5, 2][-2:], [-1, -1])
        self.assertNotIn((4, 2), cases)

    def test_centre_subset_must_hold_in_same_frame(self):
        sensor, *rest = fixture()
        sensor['dense'][0, 23, 2] = False
        with self.assertRaisesRegex(ValueError, 'centres'):
            sc.align(sensor, *rest)
        sensor['dense'] = sensor['sparse'].astype(int)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            sc.align(sensor, *rest)

    def test_reject_misalignment_and_unavailable_states(self):
        s, m, f, p = fixture()
        for fields, key, value, message in (
                (m, 'ids', m['ids'][::-1], 'order'), (p, 'contact', p['y'], 'physical'),
                (m, 'hy', m['hy']-1, 'alert'), (f, 'hy_6802_hit', f['geometry_6802_hit'], 'seed'),
                (f, 'hy_pair', p['y'], 'withdrawn')):
            with self.subTest(key=key), patch.dict(fields, {key: value}):
                with self.assertRaisesRegex(ValueError, message):
                    sc.align(s, m, f, p)

    def test_prior_counts_guard_even_when_aggregate_hit_count_stays_fixed(self):
        args = fixture()
        with patch.object(sc, 'REPLAY', pins(args)):
            sensor = args[0]
            sensor['sparse'][0, 23, 2] = False
            sensor['sparse'][0, 48, 2] = True
            with self.assertRaisesRegex(ValueError, 'M23 replay'):
                sc.report(*args)

    def test_pinned_inputs_and_exclusive_receipt(self):
        args = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths, hashes = {}, {}
            for key, data in zip(('dense', 'model', 'fit', 'panel'), args, strict=True):
                folder = paths[key] = out/key
                folder.mkdir()
                np.savez(folder/'cases.npz', **data)
                meta = dict(data=sc.wide.DATA, files={'cases.npz': sc.digest(folder/'cases.npz')})
                (folder/'done.json').write_text(json.dumps(meta))
                hashes[key] = sc.digest(folder/'done.json')
            (out/'dependencies').write_text(''.join(
                f"{hashes[k]}  {folder/'done.json'}\n" for k, folder in paths.items()))
            with self.assertRaisesRegex(ValueError, 'frozen pipeline'):
                sc.receipts(out, paths)
            with patch.object(sc, 'PINS', {k: hashes[k] for k in sc.PINS}), \
                    patch.object(sc, 'REPLAY', pins(args)), patch('builtins.print'):
                sc.main(out, *paths.values())
                result = json.loads((out/'done.json').read_bytes())
                self.assertEqual(result['dense'], hashes['dense'])
                with self.assertRaises(FileExistsError):
                    sc.main(out, *paths.values())
                (paths['dense']/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'cases hash dense'):
                    sc.receipts(out, paths)
                (paths['panel']/'done.json').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'reference receipt'):
                    sc.receipts(out, paths)


if __name__ == '__main__':
    unittest.main()
