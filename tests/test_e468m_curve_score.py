"""Small CPU fixtures for M5 scoring. No fitting, captures or private examples."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import curve_score as cs


def fixture(events=1):
    action = np.zeros((3*events, 34, 3))
    action[:, 2::2, 0] = np.arange(1, 17)
    action[:, 3::2, 1] = np.arange(1, 17)
    code = np.zeros(action.shape[:2], int)
    code[:3, 0] = [3, 1, 1]
    code[0, 2], code[1, 3] = 2, 2
    fixed = np.where(code % 2, 'BLOCK', 'FREE')
    active = np.where(code >= 2, 'BLOCK', 'FREE')
    sets = cs.dual.enumerate_cases(fixed, active, action)
    labels = dict(aux=np.full((*code.shape, 5), -1), contact=np.zeros_like(code, bool))
    labels['contact'][0, 3] = True
    labels['aux'][0, 2, 1] = 1
    component = np.repeat(np.arange(events), 3)
    return action, labels, code, sets, component


def prediction(code, logit=0.):
    fixed = np.full(code.shape, logit, np.float32)
    p = 1/(1+np.exp(-fixed))
    active = (code >= 2).astype(np.float32)
    state = np.stack([(1-p)*(1-active), p*(1-active), (1-p)*active, p*active], -1)
    return dict(fixed=fixed, state=state, risk=1-state[..., 0],
                support=np.zeros((*code.shape, 5), np.float32),
                gap=np.where(active, -.01, -.001).astype(np.float32))


class CurveScore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_training_receipt_and_arm_identity(self):
        manifest = self.root/'done.json'
        manifest.write_text(json.dumps(dict(arms=cs.ARMS[:-1], seeds=cs.SEEDS)))
        deps = self.root/'dependencies'

        def run():
            cs.inputs(self.root, self.root, self.root, self.root, self.root)

        for entries in ([], ['wrong'], [cs.digest(manifest)]*2):
            deps.write_text(''.join(f'{x}  {manifest}\n' for x in entries))
            with self.assertRaisesRegex(ValueError, 'training receipt'):
                run()
        deps.write_text(f'other  another-file\n{cs.digest(manifest)}  {manifest}\n')
        with self.assertRaisesRegex(ValueError, 'training or input identity'):
            run()

    @patch.object(cs.score, 'SHAPE', (3, 34))
    @patch.object(cs.score, 'SIZE', 5)
    def test_invalid_hash_joint_and_fixed_rejected(self):
        path = self.root/'p.npz'
        row = prediction(fixture()[2])
        np.savez(path, **row)
        with self.assertRaisesRegex(ValueError, 'prediction hash'):
            cs.read(path, 'other')
        for bad, msg in [(dict(state=row['state']*.9), 'joint'),
                         (dict(risk=1-row['risk']), 'joint'),
                         (dict(gap=row['gap'].astype(float)), 'shape'),
                         (dict(support=row['support']*np.nan), 'values'),
                         (dict(fixed=row['fixed']+.1), 'fixed')]:
            np.savez(path, **{**row, **bad})
            with self.assertRaisesRegex(ValueError, msg):
                cs.read(path, cs.digest(path))
        other = prediction(fixture()[2], 1.)
        for key in other:
            row[key][1] = other[key][1]
        np.savez(path, **row)
        with self.assertRaisesRegex(ValueError, 'history'):
            cs.read(path, cs.digest(path))

    @patch.object(cs.score, 'SHAPE', (3, 34))
    @patch.object(cs.score, 'SIZE', 5)
    def test_frozen_logits_and_mean_probabilities_before_decisions(self):
        files = {}
        for arm in ('curve', 'geometry'):
            for k, seed in enumerate(cs.SEEDS):
                row = prediction(fixture()[2], (-2., -2., 7.)[k]+float(arm == 'geometry'))
                row['support'][..., k], row['support'][..., 4] = 3., 2.
                path = self.root/f'{arm}_{seed}.npz'
                np.savez(path, **row)
                files[path.name] = cs.digest(path)
        frozen = {}
        rows = list(cs.predictions(self.root, files, 'curve', frozen))
        self.assertEqual([k for k, v in rows], ['6801', '6802', '6803', 'mean'])
        mean = rows[-1][1]
        expected = np.mean([1/(1+np.exp(-x)) for x in (-2., -2., 7.)])
        self.assertLess(expected, .5)
        np.testing.assert_allclose(mean['fixed_prob'], expected)
        np.testing.assert_array_equal(mean['support'].argmax(-1), 4)
        with self.assertRaisesRegex(ValueError, 'changed fixed'):
            list(cs.predictions(self.root, files, 'geometry', frozen))

    def test_support_requires_positive_sample_and_ranks_before_lookup(self):
        aux = np.array([[[1, -1, 0, 0, 0], [-1, 0, -1, 0, -1], [-1]*4+[1]]])
        logits = np.tile(np.arange(5), (1, 3, 1))
        values, picks, rank = cs.support_scores(aux, logits, np.array([[True, True, False]]))
        self.assertEqual(picks[0, 0].tolist(), [4, 3, 2, 1])
        self.assertEqual(rank.tolist(), [[0, 0, 1]])
        self.assertEqual(values['hit4'][1].tolist(), [False, True])
        self.assertEqual(int(values['joint1'][1].sum()), 0)

    def test_native_and_calibrated_release_and_quad_orientation(self):
        action, labels, code, sets, component = fixture()
        pairs = cs.roster(action, code, sets, component)
        self.assertEqual((len(pairs['same']), len(pairs['reverse'])), (2, 1))
        row = prediction(code)
        row['fixed_prob'] = np.repeat(np.array([[.5]+[0.]*33]), 3, 0)
        row['risk'] = np.where(code, .5, .49)
        row['state'][1, 0] = [.25, .25, .25, .25]
        values, aux, record = cs.measurements(code, labels, pairs, row)
        self.assertEqual(values['release_keep'][1].tolist(), [True, True])
        self.assertEqual(values['release_native_kept'][1].tolist(), [True, True])
        self.assertEqual(values['release_active_kept'][1].tolist(), [False, True])
        self.assertTrue(values['reverse_four'][1].all())
        self.assertFalse(values['reverse_active_joint'][1].any())
        self.assertTrue(values['reverse_native_joint'][1].all())
        self.assertTrue(values['same_native_joint'][1].all())
        self.assertTrue(aux['same_native_joint'][1].all())
        self.assertFalse(record['native'][1, 0])  # exactly -1 mm
        self.assertTrue(record['union'][1, 0])    # fixed probability 0.5
        row['risk'][1, 0] = .49
        row['risk'][0, 3] = .5
        values, _, _ = cs.measurements(code, labels, pairs, row)
        self.assertEqual(values['release_lose'][1].tolist(), [True, False])
        self.assertEqual(values['release_native_kept'][1].tolist(), [False, True])
        self.assertEqual(values['original_miss'][1].sum(), 1)
        self.assertEqual(values['false_contact'][1].sum(), 1)
        self.assertEqual(values['swap_tie'][1].sum(), 1)
        self.assertGreater(values['swap_win'][1].sum(), 0)
        self.assertFalse(values['reverse_four'][1].any())
        with self.assertRaisesRegex(ValueError, 'cross-component'):
            cs.roster(action, code, sets, np.arange(3))

    def test_paired_cancellations_sparse_denominators_and_ranges(self):
        ids = np.array([5, 5, 8, 8, 9])
        h = np.array([0, 1, 2, 4])
        mask = np.array([0, 1, 1, 0], bool)
        new = dict(miss=(h, mask), swap_win=(h, mask), brier=(h, mask*.2),
                   hit4=(h[:0], mask[:0]))
        old = dict(miss=(h, ~mask), swap_win=(h, ~mask), brier=(h, (~mask)*.2),
                   hit4=(h[:0], mask[:0]))
        current, previous = [cs.component_sums(rows, ids) for rows in (new, old)]
        result, counts, _ = cs.summarize(current)
        self.assertEqual(result['micro']['miss'], 2)
        self.assertAlmostEqual(result['micro']['brier'], .1)
        self.assertEqual(result['macro']['miss'], .5)
        self.assertIsNone(result['macro']['hit4'])
        self.assertEqual(counts['hit4'], dict(n=0, components=0))
        summary, private = cs.paired(new, old, current, previous, ids)
        self.assertEqual(private['miss']['gain'], [1, 0, 1])
        self.assertEqual(private['swap_win']['gain'], [1, 1, 0])
        self.assertEqual(private['brier']['loss'], [1, 1, 0])
        self.assertEqual(summary['miss']['gain'], 2)
        self.assertEqual(summary['miss']['loss'], 2)
        self.assertEqual(summary['miss']['leave_one'], [-.5, .5])
        self.assertIsNone(summary['hit4']['leave_one'])
        self.assertIsNone(cs.leave_one(np.array([0, 1]), np.array([0., 1.])))

    def test_interval_errors_average_over_whole_components(self):
        action, labels, code, sets, component = fixture(3)
        component[3:] = 1
        bounds = np.zeros((*code.shape, 2))
        gap = np.zeros_like(code, float)
        gap[:3] = .25
        overall, totals = cs.intervals(gap, bounds, action, component)
        result, counts, _ = cs.summarize(totals)
        self.assertEqual(overall['double']['n'], 3*48)
        self.assertAlmostEqual(result['micro']['gap_mae_m'], .25/3)
        self.assertAlmostEqual(result['macro']['gap_mae_m'], .125)
        self.assertEqual(result['micro']['delta_covered'], 306)
        self.assertIsNone(result['macro']['gap_correct'])
        self.assertEqual(counts['double_correct']['n'], 0)

    @patch('builtins.print')
    @patch.object(cs.score, 'SHAPE', (6, 34))
    @patch.object(cs.score, 'SIZE', 5)
    def test_report_all_controls_and_private_cases(self, _print):
        action, labels, code, sets, component = fixture(2)
        files = {}
        for arm in cs.ARMS:
            for seed in cs.SEEDS:
                row = prediction(code, -1.)
                if arm != 'curve':
                    row['gap'][0, 0] = 1.
                path = self.root/f'{arm}_{seed}.npz'
                np.savez(path, **row)
                files[path.name] = cs.digest(path)
        summary, details, changes, cases = cs.report(
            self.root, dict(files=files), action, labels, code, np.zeros((*code.shape, 2)), sets, component)
        self.assertEqual(set(summary['methods']), set(cs.ARMS))
        self.assertEqual(set(summary['paired']), set(cs.ARMS[1:]))
        self.assertEqual(summary['paired']['geometry']['mean']['release_native_flip']['gain'], 2)
        self.assertEqual(changes['geometry']['mean']['release_native_flip']['gain'], [2, 0])
        self.assertEqual(summary['fixed_only']['mean']['micro']['miss'], 5)
        self.assertEqual(summary['auxiliary']['curve']['mean']['micro']['miss'], 2)
        self.assertEqual(cases['curve_mean_rank'].shape, code.shape)
        self.assertEqual(details['ids'], [0, 1])
        json.dumps(summary, allow_nan=False)
        cs.wide_score.save_private(self.root, details, changes, cases)
