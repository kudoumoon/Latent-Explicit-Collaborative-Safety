"""Small CPU fixtures for the M4 scorer. No private labels or model execution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import witness_score as ws


def actions(n):
    return np.tile([[.1, 0., 0.], [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]], (n, 1, 1))


class WitnessScore(unittest.TestCase):
    def test_partition_replay_uses_components_instead_of_fold_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, group = root/'data', root/'group'
            data.mkdir()
            group.mkdir()
            ids = np.arange(195)//3
            connected = ids.copy()
            connected[:6] = [2]*3 + [3]*3
            columns = dict(group=ids, component=connected, parent=ids, asset=connected,
                           family=np.where(ids < 13, 3, 1))
            np.savez(data/'targets.npz', **columns)
            meta = dict(targets=ws.digest(data/'targets.npz'), split='train')
            (data/'done.json').write_text(json.dumps(meta))
            data_pin = ws.digest(data/'done.json')
            fold, linked, rows = ws.partition.design(columns)
            values = {k: np.stack([r[k] for r in rows]) for k in rows[0]}

            def save():
                np.savez(group/'partition.npz', fold=fold, linked=linked, **values)
                split = dict(prepared=data_pin, files={'partition.npz': ws.digest(group/'partition.npz')})
                (group/'done.json').write_text(json.dumps(split))
                return ws.digest(group/'done.json')

            with patch.object(ws.wide, 'DATA', data_pin):
                with patch.object(ws.wide, 'GROUP', save()):
                    np.testing.assert_array_equal(ws.components(group, data), connected[:39])
                    (group/'partition.npz').write_bytes(b'bad archive')
                    with self.assertRaisesRegex(ValueError, 'partition files'):
                        ws.components(group, data)
                fold[0] = (fold[0]+1) % 4
                with patch.object(ws.wide, 'GROUP', save()):
                    with self.assertRaisesRegex(ValueError, 'partition replay'):
                        ws.components(group, data)

    def test_mismatched_training_identity_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, value in [('group', 'wrong'), ('dataset', 'wrong'), ('arms', list(ws.ARMS)[1:]),
                                ('seeds', [6801, 6802])]:
                meta = dict(group=ws.wide.GROUP, dataset=ws.wide.DATA, arms=ws.ARMS, seeds=ws.SEEDS)
                meta[name] = value
                (root/'done.json').write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, 'training or input identity'):
                    ws.inputs(root, root/'unopened', root/'unopened', root)

    def test_unknown_labels_are_not_local_negatives(self):
        aux = np.array([[-1, 0, 1, -1]])
        point = np.array([[1., .2, .75, .3]])
        avail = np.array([[.1, .9, .8, .3]])
        row = ws.calibration(aux, point, avail)
        self.assertEqual(row['point_positive'], dict(n=1, brier=.0625))
        self.assertEqual(row['point_negative']['n'], 1)
        self.assertAlmostEqual(row['point_negative']['brier'], .04)
        self.assertAlmostEqual(row['avail_known']['brier'], .025)
        self.assertAlmostEqual(row['avail_unknown']['brier'], .05)
        empty = ws.calibration(np.full_like(aux, -1), point, avail)
        self.assertEqual(empty['point_negative'], dict(n=0, brier=None))

    def test_block_orientation_unit_averaging_and_component_weight(self):
        aux = np.array([[[1, 0, 1, -1]], [[0, 1, 0, 1]], [[0, -1, -1, 0]],
                        [[1, -1, -1, -1]], [[0, -1, -1, -1]], [[-1]*4]])
        p = np.array([[[.75, .25, .5, .8]], [[.5, .5, .25, .2]], [[.75, .3, .2, .9]],
                      [[0., .1, .1, .1]], [[.5, .3, .2, .1]], [[.9]*4]])
        pairs = [(0, 0, 1, 0), (0, 0, 2, 0), (3, 0, 4, 0), (3, 0, 5, 0)]
        y = np.array([[1, 0, 1, 1, 0, 0]], bool).T
        risk = np.array([[.5, .49, .4, .3, .8, .2]]).T
        component = np.array([2]*3 + [4]*3)
        stats, _ = ws.compare_local(ws.pair_index(aux, pairs), p, risk, y, component)
        self.assertEqual(stats['possible'], 4)
        self.assertEqual(stats['blocks']['n'], 5)
        self.assertEqual(stats['directed']['n'], 4)
        self.assertEqual(stats['units']['n'], 3)
        self.assertEqual(stats['units']['tie'], 1)
        self.assertAlmostEqual(stats['units']['margin'], -.25/3)
        self.assertAlmostEqual(stats['components']['margin'], (.125-.5)/2)
        self.assertEqual(stats['macro_win_rate'], .25)
        self.assertEqual(stats['flip'], dict(n=2, local_win=1, order=1, both=1,
                                            local_and_order=1, local_and_both=1))
        with self.assertRaisesRegex(ValueError, 'cross-component'):
            ws.compare_local(ws.pair_index(aux, pairs), p, risk, y, np.arange(6))

    def test_no_cross_event_same_history_and_equal_alt_only(self):
        aux = np.full((6, 4, 2), -1, np.int8)
        aux[0, :, 0] = [0, 0, 1, 0]
        aux[3, 2, 0] = 0
        roster = ws.local_roster(aux, actions(6), np.arange(6)//3)
        self.assertEqual(len(roster['swap'][1]), 0)
        self.assertEqual(len(roster['action'][1]), 3)
        self.assertEqual(len(roster['alt'][1]), 1)
        risk = np.zeros(aux.shape[:2])
        s, _ = ws.compare_local(roster['swap'], aux*.1, risk, risk > 0, np.zeros(6))
        self.assertEqual(s['components']['n'], 0)
        self.assertIsNone(s['macro_win_rate'])

    def test_fixed_invariance_within_and_across_arms(self):
        state = np.zeros((6, 2, 4))
        state[..., 1], state[..., 3] = .2, .3
        fixed = np.full((6, 2), .5)
        self.assertEqual(ws.fixed_check(state, fixed), dict(history_max=0., witness_max=0.))
        with self.assertRaisesRegex(ValueError, 'shared fixed'):
            ws.fixed_check(state, fixed+.01)
        state[0, 0, 3] += .01
        with self.assertRaisesRegex(ValueError, 'shared fixed'):
            ws.fixed_check(state, state[..., 1]+state[..., 3])

    @patch.object(ws.score, 'SHAPE', (1, 1))
    @patch.object(ws.score, 'SIZE', 2)
    def test_local_logit_validation_and_probability_average(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for seed, logit in zip(ws.SEEDS, (0., 1., 4.)):
                v = np.full((1, 1, 2), logit, dtype=np.float32)
                for arm in ('witness', 'unbound'):
                    np.savez(root/f'{arm}_{seed}.npz', point=v, avail=-v, site=v)
                rows.append((str(seed), None, None, None))
            rows.append(('mean', None, None, None))
            with patch.object(ws.evaluate, 'read', return_value=iter(rows)):
                local = list(ws.predictions(root, {}, 'unbound'))[-1][-1]
            expected = np.mean(1/(1+np.exp(-np.array([0., 1., 4.]))))
            np.testing.assert_allclose(local['point'], expected)
            np.testing.assert_allclose(local['avail'], 1-expected)
            path = root/f'unbound_{seed}.npz'
            np.savez(path, point=-v, avail=-v, site=v)
            with self.assertRaisesRegex(ValueError, 'changed local'):
                ws.local_predictions(root, 'unbound', seed)
            np.savez(path, point=v*np.nan, avail=v, site=v)
            with self.assertRaisesRegex(ValueError, 'local logits'):
                ws.local_predictions(root, 'unbound', seed)

    @patch('builtins.print')
    @patch.object(ws.evaluate, 'metrics', side_effect=lambda *args: dict(miss=1, free=0, paired={}))
    def test_all_controls_transfers_and_private_component_records(self, _metrics, _print):
        code = np.zeros((6, 4), int)
        code[[0, 3], 2] = 2
        aux = np.zeros((6, 4, 2), np.int8)
        aux[[0, 3], 2, 0] = 1
        labels = dict(y=code > 0, contact=np.zeros_like(code, bool), aux=aux,
                      kind=np.zeros_like(code), proxy=np.zeros((6, 4, 1, 4), bool))
        labels['contact'][4, 3] = True

        def predict(folder, meta, arm):
            r = np.zeros_like(code, dtype=float)
            r[0 if arm == 'witness' else 3, 2] = .5
            r[4, 3] = float(arm == 'witness')
            p = np.stack((1-r, r*0, r, r*0), axis=-1)
            yield 'mean', r, p, np.tile(np.arange(4), (6, 4, 1)), dict(point=aux*.9, avail=aux*.8)

        with patch.object(ws, 'predictions', predict):
            results = ws.report(None, {}, actions(6), labels, code, None, np.array([3]*3+[5]*3))
        methods, versus, changes, details, cases = results
        self.assertEqual(set(methods), set(ws.ARMS))
        self.assertEqual(set(versus), set(ws.ARMS[1:]))
        self.assertEqual(versus['geometry']['contact'], dict(saved=1, lost=0))
        row = changes['geometry']['mean']
        self.assertEqual(row['overall']['miss'], dict(gain=1, loss=1))
        self.assertEqual(row['components'][0]['swap_both'], dict(gain=2, loss=0))
        self.assertEqual(row['components'][1]['swap_both'], dict(gain=0, loss=2))
        self.assertEqual(row['overall']['local_swap_flip_joint'], dict(gain=2, loss=2))
        self.assertEqual(details['witness_mean']['ids'], [3, 5])
        self.assertEqual(cases['unbound_point'].shape, (6, 4, 2))
        json.dumps(results[:-1], allow_nan=False)
