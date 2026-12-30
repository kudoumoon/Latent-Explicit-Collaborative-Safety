"""Synthetic CPU checks for M7b scoring. No training panel or model execution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import material_score as ms


def fixture():
    action = np.zeros((6, 34, 3))
    action[:, 2::2, 0] = action[:, 3::2, 1] = np.arange(1, 17)
    code = np.zeros(action.shape[:2], int)
    code[:3, 0] = [3, 1, 1]
    code[0, 2], code[1, 3] = 2, 2
    fixed = np.where(code % 2, 'BLOCK', 'FREE')
    active = np.where(code >= 2, 'BLOCK', 'FREE')
    sets = ms.dual.enumerate_cases(fixed, active, action)
    labels = dict(aux=np.full((*code.shape, 5), -1), contact=np.zeros_like(code, bool))
    labels['contact'][0, 3] = True
    labels['aux'][0, 2, 1] = 1
    valid = np.ones((6, 5), bool)
    valid[:, -1] = False
    mask = np.zeros_like(valid)
    mask[:3, 1] = True
    truth = dict(valid=valid, mask=mask, displacement=np.zeros((3, 3, 3)))
    return action, labels, code, sets, truth, np.array([4]*3+[7]*3)


def prediction(code, logit=-2.):
    fixed = np.full(code.shape, logit, np.float32)
    p = 1/(1+np.exp(-fixed))
    active = (code >= 2).astype(np.float32)
    state = np.stack([(1-p)*(1-active), p*(1-active), (1-p)*active, p*active], -1)
    return dict(fixed=fixed, state=state, risk=1-state[..., 0], active=active,
                source=np.full((len(code), 5), logit, np.float32),
                support=np.full((*code.shape, 5), -10., np.float32),
                motion=np.zeros((len(code), 3, 5, 3), np.float32))


@patch.object(ms.score, 'SHAPE', (6, 34))
@patch.object(ms.score, 'SIZE', 5)
class MaterialScore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_receipts_pin_both_training_and_clock(self):
        train, clock = self.root/'train', self.root/'clock'
        for path in (train, clock, self.root):
            path.mkdir(exist_ok=True)
            (path/'done.json').write_text('{}')
        paths = [p/'done.json' for p in (train, clock)]

        def run():
            ms.inputs(self.root, train, clock, self.root, None, None)

        for ids in [[0], [1], [0, 1, 1], [0, 1]]:
            (self.root/'dependencies').write_text(''.join(
                f'{ms.digest(paths[k])}  {paths[k]}\n' for k in ids))
            with self.assertRaisesRegex(ValueError, 'training identity' if ids == [0, 1] else 'receipt'):
                run()

    def test_supervision_uses_all_three_axes_and_excludes_nonactive_centres(self):
        truth = fixture()[4]
        valid, mask = truth['valid'], truth['mask']
        xyz = np.arange(6*5*3).reshape(6, 5, 3)
        past = np.zeros((6, 3, 5, 3))
        shifts = np.array([[.3, .4, 0.], [0., -.25, 0.], [0., 0., -.75]])
        past[:3, :, 1] = xyz[:3, None, 1]+shifts
        path = self.root/'material.npz'

        def load():
            np.savez(path, mask=mask, past=past)
            meta = dict(files={path.name: ms.digest(path)}, usable_centres=3)
            return ms.material_truth(path, meta, valid, xyz)

        truth = load()
        np.testing.assert_allclose(truth['displacement'], np.tile(shifts, (3, 1, 1)))
        source = np.zeros_like(valid, float)
        source[:, -1] = 1.  # invalid high scores cannot consume the nomination budget
        source[0, 1], source[1, 1], source[4, 2] = .5, .499, .5
        motion = np.zeros_like(past)
        motion[:, :, 0] = 100.
        motion[0, 0, 1] = -shifts[0]
        metrics, record = ms.centre_scores(truth, source, motion)
        self.assertEqual(metrics['source_hit1'][1].tolist(), [True, True, False])
        self.assertEqual(metrics['source_hit4'][0].tolist(), [0, 1, 2])
        self.assertEqual(metrics['source_miss'][1].sum(), 2)
        self.assertEqual(metrics['source_false'][1].sum(), 1)
        self.assertEqual(len(metrics['source_false'][0]), 21)
        self.assertFalse((record['source_picks'] == 4).any())
        np.testing.assert_allclose(metrics['motion_24_mae_m'][1], [1., .5, .5])
        np.testing.assert_allclose(metrics['motion_36_mae_m'][1], .25)
        np.testing.assert_allclose(metrics['motion_42_mae_m'][1], .75)
        past[3, 0, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'material supervision'):
            load()

    def test_joint_probabilities_hash_shape_and_nonfinite_predictions(self):
        row = prediction(fixture()[2])
        path = self.root/'p.npz'
        np.savez(path, **row)
        with self.assertRaisesRegex(ValueError, 'prediction hash'):
            ms.read(path, 'wrong')
        for key, bad, message in [('state', row['state']*.95, 'joint'),
                                  ('active', 1-row['active'], 'joint'),
                                  ('risk', 1-row['risk'], 'joint'),
                                  ('fixed', row['fixed']+1, 'fixed'),
                                  ('source', row['source'].astype(float), 'shape'),
                                  ('support', -row['support'], 'log support'),
                                  ('motion', row['motion'][:, :2], 'shape'),
                                  ('motion', row['motion']*np.nan, 'values')]:
            with self.subTest(field=key):
                np.savez(path, **{**row, key: bad})
                with self.assertRaisesRegex(ValueError, message):
                    ms.read(path, ms.digest(path))

    def test_average_probabilities_before_threshold_and_rank(self):
        files = {}
        for k, seed in enumerate(ms.SEEDS):
            row = prediction(fixture()[2], (-2., -2., 7.)[k])
            row['support'][..., 0] = (-2., -2., 0.)[k]
            row['support'][..., 1] = -1.
            row['motion'][:] = k
            path = self.root/f'material_{seed}.npz'
            np.savez(path, **row)
            files[path.name] = ms.digest(path)
        frozen = {}
        outputs = list(ms.predictions(self.root, files, 'material', frozen))
        self.assertEqual([k for k, _ in outputs], ['6801', '6802', '6803', 'mean'])
        mean = outputs[-1][1]
        expected = np.mean(1/(1+np.exp(-np.array([-2., -2., 7.]))))
        self.assertLess(expected, .5)
        for key in ('source', 'fixed_prob'):
            np.testing.assert_allclose(mean[key], expected)
        self.assertAlmostEqual(mean['risk'][0, 1], expected)
        np.testing.assert_array_equal(mean['motion'], 1.)
        np.testing.assert_array_equal(mean['support'].argmax(-1), 0)
        frozen[ms.SEEDS[0]] += .1
        with self.assertRaisesRegex(ValueError, 'changed fixed'):
            list(ms.predictions(self.root, files, 'material', frozen))

    def test_rank_can_win_without_both_alarms_correct(self):
        action, labels, code, sets, truth, component = fixture()
        pairs = ms.cs.roster(action, code, sets, component)
        row = prediction(code)
        row['fixed_prob'] = ms.probability(row['fixed'])
        row['risk'][:, 2] = [.6, .5, .49, 0., 0., 0.]
        row['risk'][:, 3] = [.5, .2, .2, 0., 0., 0.]
        row['support'][0, 2] = [-.5, -.7, -.2, -.3, -.4]
        values, record = ms.measurements(code, labels, pairs, truth, row)
        expected = dict(swap_win=2, swap_tie=1, swap_both=1, swap_quiet=1, swap_reversed=1,
                        swap_double=1, active_miss=1, false_free=1, false_contact=1,
                        fixed_miss=2, dual_miss=0, original_miss=2, hit4=0, swap_active_flip=4)
        for key, count in expected.items():
            self.assertEqual(values[key][1].sum(), count, key)
        self.assertEqual(len(values['hit4'][0]), 1)
        self.assertEqual(record['picks'][0, 2].tolist(), [2, 3, 4, 0])
        self.assertEqual(values['swap_joint4'][1].sum(), 0)
        row['support'][0, 2, 1] = -.1
        row['risk'][1, 2] = .49
        values, _ = ms.measurements(code, labels, pairs, truth, row)
        self.assertEqual(values['swap_joint4'][1].sum(), 2)
        success = ms.swap_success(pairs, values['swap_both'][1], component)
        self.assertEqual(success, dict(endpoints=1, histories=1, components=1))

    @patch('builtins.print')
    def test_all_controls_matched_direction_and_private_files(self, _print):
        inputs = fixture()
        code = inputs[2]
        files = {}
        for arm in ms.ARMS:
            for seed in ms.SEEDS:
                row = prediction(code)
                if arm == 'geometry':
                    row['motion'][0, 0, 1, 0] = .75
                    row['source'][3, 0] = 1.
                path = self.root/f'{arm}_{seed}.npz'
                np.savez(path, **row)
                files[path.name] = ms.digest(path)
        summary, details, changes, cases = ms.report(self.root, dict(files=files), *inputs)
        self.assertEqual(set(summary['methods']), set(ms.ARMS))
        self.assertEqual(set(summary['paired']), set(ms.ARMS[1:]))
        self.assertEqual(summary['methods']['material']['mean']['swap_success'],
                         dict(endpoints=2, histories=2, components=1))
        self.assertEqual(summary['missing_centres'], 3)
        self.assertEqual(summary['denominators']['methods']['motion_mae_m'], dict(n=3, components=1))
        self.assertAlmostEqual(summary['methods']['geometry']['mean']['micro']['motion_mae_m'], .75/9)
        self.assertEqual(changes['geometry']['mean']['motion_mae_m']['gain'], [1, 0])
        self.assertEqual(changes['geometry']['mean']['source_false']['gain'], [0, 1])
        self.assertEqual(details['ids'], [4, 7])
        self.assertEqual(cases['material_mean_motion'].shape, (3, 3, 3))
        self.assertFalse(any('gap' in k or 'native' in k for k in cases))
        json.dumps(summary, allow_nan=False)
        ms.wide_score.save_private(self.root, details, changes, cases)
        row['source'][0, 1] += 1.
        np.savez(path, **row)
        files[path.name] = ms.digest(path)
        with self.assertRaisesRegex(ValueError, 'static changed source'):
            ms.report(self.root, dict(files=files), *inputs)
        row['motion'][0, 0, 1, 0] = 1.
        np.savez(path, **row)
        files[path.name] = ms.digest(path)
        with self.assertRaisesRegex(ValueError, 'static motion'):
            list(ms.predictions(self.root, files, 'static', {}))
