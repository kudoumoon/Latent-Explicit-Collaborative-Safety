import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import rigid_score as score


def fixture():
    code = np.array([[2, 0, 1, 3], [0, 0, 1, 1], [2, 0, 1, 3], [0, 0, 1, 1]])
    local = np.full((*code.shape, 5), -1, np.int8)
    local[..., 0] = code >= 2
    local[..., 1] = 0
    panel = dict(code=code, component=np.arange(4), fold=np.arange(4),
                 contact=np.zeros_like(code, bool), local=local,
                 masks_active=np.tile([True, True, True, False, False], (4, 1)),
                 swap=np.array([[0, 0, 1, 0], [2, 0, 3, 0]]),
                 alt=np.array([[0, 0, 0, 1], [2, 0, 2, 1], [2, 2, 2, 1]]))
    panel.update({k: np.empty((0, 4), int) for k in ('same', 'reverse', 'release')})
    panel['stable'] = np.broadcast_to(np.where(code % 2, .9, .01), (3, *code.shape))
    return panel


def prediction(panel, peak):
    q = np.zeros_like(panel['local'], np.float32)
    q[..., 0] = np.where(panel['code'] >= 2, peak, 0)
    activity = 1./(1.+np.exp(2.-6.*q.max(-1)))
    return dict(support=q, activity=activity.astype(np.float32), weight=np.full(4, 6.),
                bias=np.full(4, -2.), motion=np.zeros((4, 3, 5, 3), np.float32))


def references(panel):
    refs, old = {}, dict(pin='pin', order='order', methods={}, denominators={})
    for law in score.LAWS:
        f = panel['stable'] if law == 'stable' else np.zeros_like(panel['stable'])
        risk = f+(1.-f)*.125
        old['methods'][law] = {'hy': {}}
        for name in score.REFERENCES:
            method = old['methods'][law]['hy'][name] = {}
            rows = {k: risk for k in score.READOUTS}
            refs.update({f'{law}_hy_{name}_{k}': v for k, v in rows.items()})
            for i, tag in enumerate(score.TAGS):
                row = score.select(rows, i)
                values = score.prior.metrics(panel, row, row['risk'], law == 'activity')
                method[tag] = score.summarize(values, panel['component'], old['denominators'], law)
    return refs, old


class RigidScore(unittest.TestCase):
    def test_mask_replays_unknown_and_nonmembers_separately(self):
        panel = fixture()
        row = prediction(panel, .8)
        row['support'][0, 0] = [.8, .1, .2, .3, 0.]
        result = score.intervene(row, panel)
        for k, peak in dict(risk=.8, only=.8, removed=.3, separated=.1, unresolved=.2,
                            nonmember=.3, removed_nonmember=.8, removed_separated=.8,
                            empty=0.).items():
            self.assertAlmostEqual(result[k][0, 0], 1./(1.+np.exp(2.-6.*peak)), places=6)
        self.assertEqual(result['empty'][0, 1], result['risk'][0, 1])
        self.assertEqual(result['only'][0, 0], result['risk'][0, 0])

    def test_prediction_law_range_integrity_and_fold(self):
        panel = fixture()
        row = prediction(panel, .75)
        fold = np.array([0, 0, 1, 1])
        with patch.multiple(score, SHAPE=(4, 4), SIZE=5):
            self.assertLess(score.validate(row, fold), 1.e-6)
            for key, bad, reason in [
                    ('weight', -row['weight'], 'nonmonotone'),
                    ('bias', np.arange(4, dtype=float), 'fold bias'),
                    ('support', row['support']*2, 'range'),
                    ('activity', row['activity']*.9, 'activity replay'),
                    ('motion', row['motion'][..., :2], 'motion'),
                    ('weight', row['weight'].astype(np.float32), 'weight')]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                    score.validate({**row, key: bad}, fold)

    def test_rank_before_truth_includes_zeros_and_averages_support(self):
        panel = fixture()
        rows = [prediction(panel, 0.) for _ in score.SEEDS]
        rows[0]['support'][0, 0] = [0., .8, .8, .9, .95]
        rows[1]['support'][0, 0, 0] = 1.
        cases = {}
        rank = score.ranks(rows, 'hy_rigid', panel, cases)
        self.assertEqual([r[0, 0] for r in rank], [0, 1, 0, 1])
        self.assertEqual(cases['hy_rigid_picks'][0, 0, 0].tolist(), [4, 3, 1, 2])
        self.assertEqual(cases['hy_rigid_picks'][2, 0, 0].tolist(), [-1]*4)

    def test_sealed_predictions_controls_and_paired_component_changes(self):
        panel = fixture()
        refs, old = references(panel)
        train = dict(files={})
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(score, SHAPE=(4, 4), SIZE=5):
            root = Path(tmp)
            out = root/'out'
            out.mkdir()
            for arm in score.ARMS:
                for seed, peak in zip(score.SEEDS, (0., .7, .95)):
                    data = dict(source=np.zeros((4, 5), np.float32))
                    for mode in score.MODES:
                        p = peak if arm == 'hy' and mode == 'rigid' else 0.
                        data.update({mode+'_'+k: v for k, v in prediction(panel, p).items()})
                    path = root/f'{arm}_{seed}.npz'
                    np.savez(path, **data)
                    train['files'][path.name] = score.digest(path)
                    for k in range(4):
                        path = root/f'{arm}_{seed}_{k}.pt'
                        laws = {m: dict(weight=torch.tensor([[6.]]), bias=torch.tensor([-2.]))
                                for m in score.MODES}
                        torch.save(dict(arm=arm, seed=seed, fold=k, test=[k], laws=laws,
                                        train=np.flatnonzero(panel['fold'] != k).tolist()), path)
                        train['files'][path.name] = score.digest(path)
            args = ('fit', train, panel, refs, old)
            with patch.object(score, 'inputs', return_value=args), patch('builtins.print'):
                score.main(out, root, None, None, None)
            report = json.loads((out/'done.json').read_bytes())
            result = report['methods']['stable']['hy']['rigid']
            self.assertEqual(result['6801']['micro']['active_miss'], 2)
            for key in ('active_decisive', 'active_gained_decisive', 'active_hit1', 'swap_both'):
                self.assertEqual(result['mean']['micro'][key], 2)
            self.assertEqual(result['mean']['micro']['physical_hit4'], 4)
            self.assertEqual(report['denominators']['activity']['brier']['n'], 8)
            self.assertEqual(report['denominators']['activity']['alt_both']['n'], 2)
            self.assertNotIn('physical_hit1', report['denominators']['activity'])
            for name in (*score.REFERENCES, *score.ABLATIONS):
                diff = report['paired']['activity'][name]['mean']
                self.assertEqual(diff['active_miss']['by_component']['gain'], [1, 0, 1, 0])
                self.assertEqual(diff['swap_both']['gain'], 2)
            self.assertEqual(score.digest(out/'cases.npz'), report['files']['cases.npz'])
            with np.load(out/'cases.npz') as z:
                self.assertEqual(z['hy_rigid_picks'].shape, (3, 4, 4, 4))
                self.assertIn('stable_hy_repeat_risk', z)
                self.assertIn('activity_shifted_point_separated', z)
                np.testing.assert_array_equal(z['stable_hy_rigid_removed'], z['stable_hy_rigid_empty'])
            train['files']['hy_6801.npz'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'sealed prediction'):
                score.read_arm(root, train, 'hy', panel)
            refs['activity_hy_repeat_risk'][0, 0, 0] = 1.
            with self.assertRaisesRegex(ValueError, 'M15d replay'):
                score.controls(panel, refs, old)

    def test_receipts_align_archives_and_reject_tampered_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fit, claims, static, pairs = [out/k for k in ('fit', 'claims', 'static', 'pairs')]
            for d in (fit, claims, static, pairs):
                d.mkdir()
            code = np.repeat(np.arange(4), [981, 249, 54, 42]).reshape(score.SHAPE)
            comp = np.arange(39) % 11
            contact = np.zeros_like(code, bool)
            contact[0, :4] = True
            roster = dict(code=code, component=comp, fold=comp % 4, contact=contact)
            roster.update({k: np.empty((0, 4), int) for k in score.ROSTER if k not in roster})
            local = np.full((*score.SHAPE, score.SIZE), -1, np.int8)
            local.reshape(-1, score.SIZE)[-90:, 0] = 1
            np.savez_compressed(claims/'cases.npz', **roster, local=local,
                                masks_active=np.ones((39, score.SIZE), bool))
            stable = np.zeros((3, *score.SHAPE))
            refs = {f'{law}_hy_{name}_{key}': stable for law in score.LAWS
                    for name in score.REFERENCES for key in score.READOUTS}
            np.savez_compressed(static/'cases.npz', **roster, stable_fixed=stable,
                                stable_hy_content=stable)
            np.savez_compressed(pairs/'cases.npz', **roster, **refs, stable=stable)

            def receipt(folder, **fields):
                if folder != fit:
                    fields['files'] = {'cases.npz': score.digest(folder/'cases.npz')}
                path = folder/'done.json'
                path.write_text(json.dumps(fields))
                return score.digest(path)

            shared = dict(public='observations', target='targets')
            data = dict(group='folds', data='input', owners='owners')
            receipt(fit, architecture='RigidField', arms=score.ARMS, modes=score.MODES,
                    seeds=score.SEEDS, cache=score.prior.sf.CACHE, labels=score.prior.sf.LABELS,
                    identity=score.prior.sf.PARENT, clock='clock', **shared, **data)
            a = receipt(claims, clock='clock', **shared)
            b = receipt(static, score=a, **shared, **data)
            c = receipt(pairs, claims=a, static=b, components=list(range(11)))
            (out/'dependencies').write_text(''.join(
                f"{score.digest(d/'done.json')}  {d/'done.json'}\n" for d in (fit, claims, static, pairs)))
            with patch.multiple(score.prior, CLAIMS=a, STATIC=b), patch.object(score, 'PAIRS', c):
                args = (out, fit, claims, static, pairs)
                self.assertEqual(set(score.inputs(*args)[3]), set(refs))
                (pairs/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'M15 cases'):
                    score.inputs(*args)
