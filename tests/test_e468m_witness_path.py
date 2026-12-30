"""Synthetic M4 readout and intervention fixtures. No source captures or real predictions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import witness_path as w


class PathAudit(unittest.TestCase):
    def test_exact_two_order_attribution_and_unknown(self):
        x = np.log([[[.9, .2], [.9, .2]], [[.1, .8], [.1, .8]]])
        marked = np.array([[True, False], [False, False]])
        law = np.array([[1., 1., 0.]]*2)
        fixed = np.full((2, 2), .2)
        high, low, local, other = w.decompose(x, marked, fixed, law)
        self.assertAlmostEqual(local[0, 0], .5*(np.log(.9/.8)+np.log(.9/.2)))
        self.assertGreater(local[1, 0], 0)
        self.assertLess(other[1, 0], 0)
        np.testing.assert_allclose(local+other, high-low)
        np.testing.assert_array_equal(local[:, 1], 0.)
        np.testing.assert_allclose(w.decompose(x[::-1], marked, fixed, law)[2], -local)

    def test_local_point_can_win_while_product_loses(self):
        shape = (2, 1, 2)
        raw = dict(point=np.array([[[2., -3.]], [[1., -3.]]]),
                   avail=np.array([[[-4., .1]], [[0., .1]]]), fixed=np.zeros(shape[:2]))
        mask = np.array([[[1, -1]], [[0, -1]]])
        ids = np.array([[0, 1, 0]])
        law = np.array([[0., 1., 0.]]*2)
        for arm in ('witness', 'unbound'):
            q = raw['point'] if arm == 'witness' else raw['point'][..., ::-1]
            m = (w.sigmoid(q)*w.sigmoid(raw['avail'])).sum(-1)
            raw['risk'] = .5+.5*m/(1+m)
            rows = w.local_path(raw, mask, ids, law, arm)
            self.assertGreater(rows['point'][0], 0.)
            self.assertLess(rows['product'][0], 0.)
            self.assertLess(rows['local_risk'][0], 0.)
            if arm == 'unbound':
                self.assertEqual(rows['read_point'][0], 0.)
            data = {k: x[None] for k, x in rows.items()}
            w.transitions(data, np.array([True]), raw['risk'][None], ids)
            self.assertEqual(data['point_win_product_loss'].item(), 1)
            raw['risk'] += .01
            with self.assertRaisesRegex(ValueError, 'risk replay'):
                w.local_path(raw, mask, ids, law, arm)

    def test_fixed_attenuation_can_mimic_action_selectivity(self):
        # The edit changes conditional activity equally for both commands.
        f = np.array([.1, .9])
        q = np.full((1, 1, 3, 2, 2), .5)
        q[0, 0, 1, 0] = .4
        state = np.stack([(1-f)*(1-q), f*(1-q), (1-f)*q, f*q], -1)
        prob, logit = w.conditional(state)
        for v, expected in [(1-state[..., 0], .08), (prob, 0), (logit, 0)]:
            effects = w.contrasts(v, np.array([True]), np.array([False]))
            self.assertAlmostEqual(effects['unchanged_selective'].item(), expected)
            self.assertTrue(np.isnan(effects['active_switch_selective']).all())

    def test_domains_and_component_weight(self):
        p, l = w.conditional(np.array([[0., 1., 0., 0.], [.5, .5, 0., 0.], [0., 0., .9, .1]]))
        self.assertTrue(np.isnan(p[0]) and np.isnan(l).all())
        np.testing.assert_array_equal(p[1:], [0., 1.])
        r = w.summarize(np.array([[1., 1., -1., np.nan], [np.nan]*4]), np.array([2, 2, 1, 0]))
        self.assertEqual(r['components'], [2, 0])
        self.assertEqual(r['macro'], [0., None])
        self.assertEqual(r['mean'], [1/3, None])
        self.assertEqual(r['missing'], [1, 4])
        self.assertEqual(r['tie'], [0, 0])

    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out, train, evaluation, swap = [Path(tmp.name)/s for s in ('out', 'fit dir', 'eval', 'swap')]
        for folder in (out, train, evaluation, swap):
            folder.mkdir()

        def write(folder, meta, name, **data):
            path = folder/name
            if path.suffix == '.pt':
                torch.save(data, path)
            elif path.suffix == '.npz':
                np.savez(path, **data)
            else:
                path.write_text(json.dumps(data['rows']))
            meta['files'][name] = w.digest(path)

        def pin(folder, obj):
            path = folder/'done.json'
            path.write_text(json.dumps(obj, allow_nan=False))
            with (out/'dependencies').open('a') as fp:
                fp.write(f'{w.digest(path)}  {path}\n')
            return w.digest(path)

        code = np.zeros((39, 4), int)
        code[::3, :3] = 2
        code[:18:3, 3] = 2
        code[18:21, 3] = [3, 1, 1]
        component = (np.arange(39)//3) % 11
        aux = np.zeros((*code.shape, 2), np.int8)
        aux[..., 0] = code//2
        aux[0, 0, 0] = -1
        labels = dict(code=code, component=component, contact=np.zeros_like(code, bool))
        train_meta = dict(geo=w.fit.GEO, field=w.fit.FIELD, steps=w.fit.wide.STEPS, capture=w.CAPTURE,
                          dataset=w.fit.wide.DATA, group=w.fit.wide.GROUP, owners=w.fit.OWNERS,
                          public=w.score.PUBLIC, target=w.fit.TARGET, arms=w.ARMS, seeds=w.SEEDS, files={})
        ev = dict(script=w.digest(Path(w.score.__file__)), arms=w.ARMS, seeds=w.SEEDS, components=11,
                  threshold=.5, sources={k: train_meta[k] for k in ('dataset', 'group', 'owners',
                                                                     'public', 'target')},
                  methods={}, files={})
        panels = dict(original=dict(n=89, stable=14, blocks=89), tight=dict(n=0, stable=0, blocks=0))
        sw = dict(levels=w.LEVELS, edit=w.EDIT, panels=panels, files={})
        rows = []
        for h, d in zip(*np.nonzero(code == 2)):
            for k in [h+1, h+2]:
                rows.append(dict(h=int(h), k=int(k), d=int(d), parent=int(h//3), matched_control=bool(rows),
                                 stable=[3] if h >= 18 and d == 2 else [], matched={'ids': [0]},
                                 clear={'ids': [1]}, indices_kept=[]))
        cases, selected = w.roster(rows, dict(**labels, aux=aux), panels)
        write(swap, sw, 'roster.json', rows=rows)
        write(swap, sw, 'labels.npz', **labels)
        arrays = dict(**labels, aux=aux)
        hist = np.array([[r[1], r[2]] for r in cases[1:]])
        for arm in w.ARMS:
            law = dict(weight=torch.tensor([[0., 1.], [0., 1.]]), bias=torch.zeros(2))
            data = []
            for seed in w.SEEDS:
                if arm != 'unbound':
                    for fold in range(4):
                        test = component % 4 == fold
                        readout = {arm: law}
                        if arm == 'witness':
                            readout.update(unbound=law)
                        write(train, train_meta, f'{arm}_{seed}_{fold}.pt', seed=seed,
                              arm=arm, fold=fold, readout=readout, test=np.flatnonzero(test).tolist(),
                              train=np.flatnonzero(~test).tolist())
                point = np.zeros_like(aux, np.float32)
                point[..., 0] = (2*(code//2)-1)*(seed-6800)
                avail = np.zeros_like(point)
                fixed = np.full(code.shape, -2., np.float32)
                f = w.sigmoid(fixed)
                m = (w.sigmoid(point)*w.sigmoid(avail)).sum(-1)
                q = m/(1+m)
                s = np.stack([(1-f)*(1-q), f*(1-q), (1-f)*q, f*q], -1)
                row = dict(risk=1-s[..., 0], state=s, point=point, avail=avail, fixed=fixed)
                write(train, train_meta, f'{arm}_{seed}.npz', **row)
                data.append(row)
            for key in ('point', 'avail', 'state', 'risk'):
                arr = np.stack([r[key] for r in data])
                value = (w.sigmoid(arr.astype(float)).mean(0) if key in ('point', 'avail')
                         else w.intervene.levels(arr)[-1])
                arrays[arm+'_'+key] = value
            ev['methods'][arm] = {}
            r = np.stack([row['risk'] for row in data])
            for name, level in zip(w.LEVELS, w.intervene.levels(r)):
                both = [level[h, a] >= .5 > level[k, a] for _, h, k, a, _ in cases]
                ev['methods'][arm][name] = dict(paired=dict(switch_order=90, both_correct=int(sum(both))),
                                                  local=dict(swap=dict(flip=dict(n=88, local_win=88,
                                                                               both=int(sum(both[2:]))))))
            oof = r[:, hist]
            state = np.stack([row['state'] for row in data])[:, hist]
            arr = np.concatenate([oof[..., None], state], -1)[:, :, None].repeat(3, axis=2)
            write(swap, sw, 'original_'+arm+'.npz', oof=oof, state=arr[..., 1:], risk=arr[..., 0])
            panels['original'][arm] = w.intervene.report(arr, cases[1:], code, labels['contact'], arm)
        write(evaluation, ev, 'cases.npz', **arrays)
        ev['train'] = sw['train'] = pin(train, train_meta)
        pin(evaluation, ev)
        pin(swap, sw)
        return out, train, evaluation, swap

    def test_complete_replay_and_tampering(self):
        out, train, evaluation, swap = self.fixture()
        with patch.object(w, 'SHAPE', (39, 4)), patch.object(w, 'SIZE', 2):
            w.main(out, train, evaluation, swap)
        result = json.loads((out/'done.json').read_bytes())
        self.assertEqual(result['roster']['path']['labelled'], 88)
        self.assertEqual(result['roster']['original']['unmatched'], 1)
        report = result['results']
        self.assertEqual(report['path']['point']['witness']['n'], [88]*4)
        self.assertEqual(report['path']['risk']['vs_geometry']['tie'], [90]*4)
        self.assertEqual(report['original']['logit_unchanged_selective']['witness']['n'], [12]*4)
        self.assertEqual(report['original']['q0_active_switch_selective']['geometry']['n'], [2]*4)
        self.assertEqual(report['tight']['risk_net']['witness']['macro'], [None]*4)
        dest = out/'paths.npz'
        self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
        self.assertEqual(w.digest(dest), result['files'][dest.name])
        with np.load(dest) as z:
            self.assertEqual(z['path_values'].shape, (len(w.ARMS), len(z['path_keys']), 4, 90))
        with self.assertRaisesRegex(ValueError, 'hash'):
            w.verified(train, {'files': {'done.json': 'mismatch'}}, 'done.json')
        (evaluation/'done.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'eval receipt'):
            w.receipt(out, (train, evaluation, swap))
