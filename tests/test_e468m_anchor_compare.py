"""CPU-only synthetic checks for M5/M6 paired replay and interval directions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import anchor_compare as ac


def bank(n=3):
    action = np.zeros((n, 34, 3))
    action[:, 2::2, 0] = np.arange(1, 17)
    action[:, 3::2, 1] = np.arange(1, 17)
    return action


class AnchorCompare(unittest.TestCase):
    def test_architecture_and_score_link(self):
        sources = {k: k for k in ('public', 'owners', 'target', 'dataset', 'group', 'fixed_from',
                                   'capture', 'field', 'geo', 'steps')}
        roster = dict(arms=list(ac.cs.ARMS), seeds=list(ac.cs.SEEDS))
        train = dict(**sources, **roster)
        score = dict(sources=sources, train=ac.M5[0], script=ac.digest(Path(ac.cs.__file__)),
                     components=11, threshold=.5, native_threshold_m=-.001, **roster)
        ac.identity('m5', ac.M5, train, score)
        with self.assertRaisesRegex(ValueError, 'original'):
            ac.identity('m5', (ac.M5[0], 'changed'), train, score)
        with self.assertRaisesRegex(ValueError, 'Anchored'):
            ac.identity('m6', ('train6', 'score6'), train, score)
        train['architecture'] = 'Anchored'
        with self.assertRaisesRegex(ValueError, 'original'):
            ac.identity('m5', ac.M5, train, score)
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            ac.identity('m6', ('train6', 'score6'), train, score)
        score['train'] = 'train6'
        ac.identity('m6', ('train6', 'score6'), train, score)

    @patch('builtins.print')
    @patch.object(ac.cs.score, 'SHAPE', (3, 34))
    @patch.object(ac.cs.score, 'SIZE', 5)
    def test_replay_seed_means_and_ledger_tampering(self, _print):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            train, score = out/'train', out/'score'
            train.mkdir()
            score.mkdir()
            action, component = bank(), np.zeros(3, int)
            code = np.zeros((3, 34), int)
            code[0, 2], code[1, 3] = 2, 2
            labels = dict(contact=np.zeros_like(code, bool), aux=np.zeros((*code.shape, 5), int))
            sets = ac.cs.dual.enumerate_cases(np.where(code % 2, 'BLOCK', 'FREE'),
                                              np.where(code >= 2, 'BLOCK', 'FREE'), action)
            inputs = action, labels, code, np.zeros((*code.shape, 2)), sets
            (train/'training.json').write_text('{}')
            for arm in ac.cs.ARMS:
                for seed, logit in zip(ac.cs.SEEDS, [-2., -2., 7.], strict=True):
                    for k in range(4):
                        (train/f'{arm}_{seed}_{k}.pt').write_bytes(b'fixture')
                    fixed = np.full(code.shape, logit, np.float32)
                    p = 1./(1.+np.exp(-fixed))
                    z = np.zeros_like(p)
                    np.savez(train/f'{arm}_{seed}.npz', fixed=fixed, risk=p, gap=fixed,
                             support=np.zeros((*code.shape, 5), np.float32),
                             state=np.stack([1.-p, p, z, z], axis=-1))
            sources = {k: k for k in ('public', 'owners', 'target', 'dataset', 'group', 'fixed_from',
                                       'capture', 'field', 'geo', 'steps')}
            roster = dict(arms=list(ac.cs.ARMS), seeds=list(ac.cs.SEEDS))
            meta = dict(architecture='Anchored', files={p.name: ac.digest(p) for p in train.iterdir()},
                        **sources, **roster)
            summary, groups, changes, cases = ac.cs.report(train, meta, *inputs, component)
            files = ac.cs.wide_score.save_private(score, groups, changes, cases)
            entry = dict(sources=sources, train='train6', script=ac.digest(Path(ac.cs.__file__)),
                         components=11, threshold=.5, native_threshold_m=-.001, files=files,
                         **summary, **roster)

            def replay():
                receipt = score/'done.json'
                receipt.write_text(json.dumps(entry, allow_nan=False))
                (out/'dependencies').write_text(f'{ac.digest(receipt)}  {receipt}\n')
                with patch.object(ac.cs, 'inputs', return_value=('train6', meta, *inputs)):
                    return ac.replay('m6', out, train, score, None, None, None, component)

            _, _, result = replay()
            self.assertFalse(result['curve_mean_alarm'].any())
            self.assertTrue((result['single_mean_gap'] == 1.).all())
            cases['single_mean_gap'][0, 1] = -1.
            path = score/'cases.npz'
            np.savez(path, **cases)
            with self.assertRaisesRegex(ValueError, 'hash cases.npz'):
                replay()
            files['cases.npz'] = ac.digest(path)
            with self.assertRaisesRegex(ValueError, 'ledger replay single_mean_gap'):
                replay()

    def test_component_cancellation_and_no_support(self):
        ids = np.array([1, 1, 3, 5, 5])
        flags = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 1, 0]], bool)
        row = ac.matched(ids, flags)
        self.assertEqual((row['gain'], row['loss']), (2, 2))
        self.assertEqual((row['improved'], row['tied'], row['worsened']), (1, 1, 1))
        self.assertAlmostEqual(row['macro_delta'], 1/6)
        self.assertEqual(row['leave_one'], [-.25, .5])
        self.assertIsNone(ac.matched(ids[:0], flags[:, :0])['macro_delta'])
        self.assertIsNone(ac.matched(ids[:1], flags[:, :1])['leave_one'])

    def test_alarm_errors_and_fixed_strata(self):
        code = np.array([[1, 2, 3, 0], [0, 0, 2, 0]])
        contact = np.array([[0, 0, 0, 1], [0, 0, 0, 0]], bool)
        alarm = np.array([[[0, 1, 1, 1], [0, 1, 0, 1]], [[1, 0, 1, 0], [1, 0, 0, 1]]], bool)
        result = ac.candidates(code, contact, np.array([0, 1]), alarm[0] & alarm[1], alarm)
        self.assertEqual(result['danger']['all']['m6_errors'], 2)
        self.assertEqual(result['fixed_only']['original']['gain'], 1)
        self.assertEqual(result['active_only']['fixed_quiet']['loss'], 1)
        self.assertEqual(result['dual']['fixed_alarm']['m5_correct'], 1)
        self.assertEqual(result['free']['original']['loss'], 1)
        self.assertEqual(result['free']['fixed_alarm']['m6_errors'], 1)
        self.assertEqual(result['contact']['all']['gain'], 1)

    def test_pair_matrix_and_risk_ties(self):
        risk = np.array([[[.1, .1], [.2, .5], [.5, .4], [.8, .6]],
                         [[.3, .6], [.5, .4], [.7, .7], [.9, .6]]])
        pairs = np.array([[i, 0, i, 1] for i in range(4)])
        fixed = (risk >= .5).all(0)
        result = ac.pair_changes(pairs, np.arange(4), fixed, risk)
        self.assertEqual(result['matrix'], [[0, 1, 0, 0], [0, 0, 1, 0],
                                            [0, 0, 0, 1], [0, 0, 0, 1]])
        self.assertEqual(result['win']['m6_correct'], 2)
        self.assertEqual(result['both']['gain'], 1)
        self.assertEqual(result['both']['loss'], 1)
        self.assertEqual(result['by_fixed']['correct']['both']['loss'], 1)
        self.assertEqual(result['by_fixed']['both_alarm']['both']['n'], 1)

    def test_closed_intervals_and_false_double_success(self):
        bounds = np.zeros((3, 34, 2))
        bounds[0, 2:8] = [[2, 3], [-2, -1], [1, 2], [2, 3], [0, 1], [-3, -1]]
        bounds[1, 2] = [0, 1]
        table = ac.grid(bank(), bounds)
        np.testing.assert_array_equal(table['intervals'][0], [[1, 3], [-2, -1], [2, 5]])
        np.testing.assert_array_equal(table['signs'][:3], [[1, -1, 1], [1, 1, 0], [0, -1, 1]])
        np.testing.assert_allclose(table['degrees'], 90.)
        gap = np.zeros((2, 3, 34), dtype=np.float32)
        gap[:, 0, 2:4] = [[3, 1], [1, -1]]
        result = ac.contrasts(table, np.zeros(3, int), gap)
        opposite = result['opposite']
        self.assertEqual(opposite['n'], 2)
        self.assertEqual(opposite['double']['m5_correct'], 2)
        self.assertEqual(opposite['both_singles']['m5_correct'], 0)
        self.assertEqual(opposite['both_singles']['gain'], 2)
        self.assertEqual(opposite['joint_matrix'], [[[0, 0], [2, 0]], [[0, 0], [0, 2]]])
        self.assertEqual(result['ambiguous_single']['joint_n'], 0)
        self.assertGreater(result['all']['double_mae_m'][0], 0)
        for k, v in enumerate(gap):
            expected = ac.cs.contrast_grid.stats(v, bounds, bank())['double']
            self.assertAlmostEqual(result['all']['double_mae_m'][k], expected['mae_m'])
            self.assertEqual(result['all']['double']['n'], expected['sign_n'])

    def test_all_arms_and_fixed_logit_mismatch(self):
        h, a = np.indices((39, 34))
        values = (h+1)*a
        values[:3, 3:16:2] = values[:3, 2:16:2]  # 7 equal responses on three history pairs.
        old = dict(component=np.repeat(np.arange(13) % 11, 3), code=a % 2,
                   contact=a == 0, bounds=np.repeat(values[..., None], 2, axis=2).astype(float),
                   alt=np.array([[k//16, 2*(k%16)+3, k//16, 2*(k%16)+2] for k in range(208)]),
                   swap=np.array([[3*(k//10), 2*k%34+1, 3*(k//10)+1, 2*k%34+1] for k in range(90)]),
                   curve_mean_fixed_prob=np.zeros(h.shape))
        for seed in ac.cs.SEEDS:
            old[f'fixed_logit_{seed}'] = np.full(h.shape, -1.)
        for arm in ac.cs.ARMS:
            old[arm+'_mean_risk'] = np.full(h.shape, .4)
            old[arm+'_mean_gap'] = values.astype(np.float32)
        new = dict(old, curve_mean_risk=np.where(a % 2, .5, .3))
        result, cases = ac.compare(old, new, bank(39))
        self.assertEqual(set(result), set(ac.cs.ARMS))
        self.assertEqual(result['curve']['alt']['both']['gain'], 208)
        self.assertEqual(result['geometry']['alt']['both']['gain'], 0)
        self.assertEqual(cases['curve_gap'].shape, (2, 39, 34))
        json.dumps(result, allow_nan=False)
        new['fixed_logit_6803'] = np.zeros(h.shape)
        with self.assertRaisesRegex(ValueError, 'fixed_logit_6803'):
            ac.compare(old, new, bank(39))
