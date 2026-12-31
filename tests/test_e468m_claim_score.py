import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import claim_score as score


def forecast(pick, fixed, active):
    blank = np.zeros((*pick.shape, 3), np.float32)
    blank[..., 0] = 1.
    probability = blank.copy()
    probability[..., 1] = np.where(pick >= 0, active, 0.)
    probability[..., 0] -= probability[..., 1]
    row = dict(pick=pick, fixed=fixed)
    for mode in score.MODES:
        row[mode+'_prob'] = probability.copy()
        row[mode+'_blank'] = blank.copy()
    return row


class FirstClaimScore(unittest.TestCase):
    def test_reject_changed_addresses_fixed_and_invalid_probabilities(self):
        pick = np.array([[0, -1]], np.int64)
        fixed = np.zeros_like(pick, np.float32)
        row = forecast(pick, fixed, .7)
        score.verify_claim(row, pick, fixed)
        for key, value in [('pick', pick+1), ('pick', pick.astype(np.int32)),
                           ('fixed', fixed+1), ('scalar_prob', np.zeros((1, 2, 3), np.float32)),
                           ('motion_prob', row['motion_prob'].astype(float)),
                           ('content_blank', row['content_prob']),
                           ('compact_prob', row['compact_prob'][:, ::-1])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.verify_claim({**row, key: value}, pick, fixed)
        row['binary_prob'][0, 1] = [.2, 0., .8]
        with self.assertRaisesRegex(ValueError, 'empty nomination'):
            score.verify_claim(row, pick, fixed)

    def test_unknown_active_nonmember_no_pick_and_fixed_are_different(self):
        panel = dict(code=np.array([[2, 0, 0, 2, 3, 1]]),
                     masks_active=np.array([[True, True, False]]),
                     local=np.array([[[1, -1, -1], [0, -1, -1], [0, -1, -1],
                                      [1, -1, -1], [1, -1, -1], [0, -1, -1]]]))
        picks = np.array([[[0, 1, 2, -1, 0, 0]]])
        positive, known = score.truth(panel, picks)
        np.testing.assert_array_equal(positive, [[[1, 0, 0, 0, 1, 0]]])
        np.testing.assert_array_equal(known, [[[1, 0, 1, 0, 0, 0]]])
        prob = np.array([[[.25, 1., .5, 1., 1., 1.]]])
        result = score.calibration(prob, positive, known, np.array([3]))
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['positives'], 1)
        self.assertEqual(result['misses'], 1)
        self.assertEqual(result['false_alarms'], 1)
        self.assertAlmostEqual(result['claim_brier'], (.75**2+.5**2)/2)
        self.assertIsNone(score.calibration(prob, positive, ~np.ones_like(known),
                                            np.array([3]))['claim_brier'])

    def test_intervene_before_averaging_and_keep_background(self):
        fixed = np.log(np.array([.25, 4., .25]))[:, None, None]
        prob = np.array([[.2, .8, 0.], [.9, .1, 0.], [.7, .3, 0.]])[:, None, None]
        blank = np.broadcast_to([.95, 0., .05], prob.shape)
        hit = np.array([True, False, True])[:, None, None]
        result = score.audit(fixed, prob, blank, hit)
        np.testing.assert_allclose(result['risk'].ravel(), [.84, .82, .44])
        np.testing.assert_allclose(result['removed'].ravel(), [.24, .82, .24])
        np.testing.assert_allclose(result['only'].ravel(), [.84, .81, .44])
        np.testing.assert_allclose(result['empty'].ravel(), [.24, .81, .24])
        self.assertNotAlmostEqual(result['risk'].mean(), 1.-.6*prob[..., 0].mean())
        self.assertLess(result['removed'].mean(), .5)

    def test_budget_counts_distinct_sites_per_action(self):
        picks = np.array([[[-1, -1, 1, 1]], [[-1, 2, 3, 2]], [[-1, 2, 3, 0]]])
        panel = dict(code=np.full((1, 4), 2), local=np.ones((1, 4, 4)))
        budget, distinct = score.nominations(panel, picks, picks >= 0)
        np.testing.assert_array_equal(distinct, [[0, 1, 2, 3]])
        self.assertEqual(budget['all']['union_histogram'], [1, 1, 1, 1])
        self.assertEqual(budget['all']['union_sites'], 6)
        self.assertEqual(budget['active']['hit'], [2, 3, 3])
        self.assertEqual(budget['all']['all_hit'], 2)

    def test_replay_paired_changes_and_archive(self):
        code = np.array([[2, 0], [0, 0], [2, 0], [0, 0]])
        local = np.full((4, 2, 4), -1, np.int8)
        local[:, :, 0] = code == 2
        panel = dict(code=code, local=local, fold=np.arange(4), contact=np.zeros_like(code, bool),
                     masks_active=np.tile([True, False, False, False], (4, 1)),
                     component=np.repeat([1, 3], 2))
        pairs = {k: np.empty((0, 4), int) for k in ('release', 'same', 'reverse')}
        pairs['swap'] = np.array([[0, 0, 1, 0], [2, 0, 3, 0]])
        pairs['alt'] = np.array([[0, 0, 0, 1], [2, 0, 2, 1]])
        train, meta, old = ({'files': {}} for _ in range(3))
        meta['parent'] = 'parent'
        baseline = {}
        fixed = np.full(code.shape, -5., np.float32)
        logit = np.full(4, -2.)
        risk = score.ws.readout(score.ms.probability(fixed), np.zeros_like(fixed),
                                np.zeros(4), logit).astype(np.float32)
        prior = dict(site='site', clock='clock', public='public', target='target',
                     methods={'hy': {'rank': baseline}})
        saved = {**panel, **pairs}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parent, model, base = [folder/name for name in ('parent', 'model', 'base')]
            for directory in (parent, model, base):
                directory.mkdir()
            def save(directory, info, key, row):
                np.savez(directory/key, **row)
                info['files'][key] = score.digest(directory/key)
            totals = np.zeros_like(local, float)
            for seed in score.ms.SEEDS:
                key = f'hy_{seed}.npz'
                support = np.zeros_like(local, np.float32)
                support[::2, 0, :2] = .25
                support[0, 0, 1] = 1. if seed == 6803 else .25
                totals += support
                row = dict(fixed=fixed, source=np.zeros((4, 4), np.float32))
                save(parent, old, key, dict(**row, valid=np.ones((4, 4), bool)))
                save(base, meta, f'hy_rank_{seed}.npz', dict(
                    **row, support=support, risk=risk, weight=np.zeros(4), bias=logit))
                pick = np.where(support.max(-1) > 0, support.argmax(-1), -1)
                save(model, train, key, forecast(pick, fixed, 1. if seed == 6803 else .45))
                saved[f'hy_rank_{seed}_picks'] = score.ws.ss.nominations(support)['picks']
                saved[f'hy_rank_{seed}_risk'] = risk
            saved['hy_rank_mean_picks'] = score.ws.ss.nominations(totals/3)['picks']
            saved['hy_rank_mean_risk'] = risk.astype(float)
            for tag in ('6801', '6802', '6803', 'mean'):
                baseline[tag] = {'micro': {'miss': 2}}
            np.savez(folder/'cases.npz', **saved)
            archive = folder/'out'
            archive.mkdir()
            args = ('pin', train, meta, old, prior, panel, pairs)
            with patch.object(score, 'inputs', return_value=args), patch('builtins.print'), \
                    patch.object(score.ws, 'SHAPE', code.shape), patch.object(score.ws, 'SIZE', 4), \
                    patch.object(score, 'ARMS', ('hy',)):
                score.main(archive, model, None, None, None, None, parent, base, folder)
                saved['hy_rank_mean_picks'][0, 0, 0] = 0
                np.savez(folder/'cases.npz', **saved)
                with self.assertRaisesRegex(ValueError, 'M14b replay'):
                    score.main(archive, model, None, None, None, None, parent, base, folder)
            result = json.loads((archive/'done.json').read_bytes())
            method = result['methods']['hy']['content']
            self.assertEqual(method['6801']['micro']['miss'], 2)
            self.assertEqual(method['mean']['micro']['miss'], 0)
            self.assertEqual(method['mean']['micro']['active_decisive'], 1)
            self.assertEqual(method['mean']['micro']['original_swap_both'], 2)
            self.assertEqual(method['mean']['claim']['n'], 6)
            self.assertEqual(method['mean']['claim']['positives'], 5)
            self.assertIsNone(result['methods']['hy']['binary']['mean']['claim'])
            changes = result['paired']['hy']['motion']['mean']
            self.assertEqual(changes['original_miss']['by_component']['gain'], [1, 1])
            self.assertEqual(changes['swap_both']['gain'], 2)
            with np.load(archive/'cases.npz') as cases:
                np.testing.assert_array_equal(cases['hy_pick'][:, 0, 0], [0, 0, 1])
                self.assertEqual(cases['hy_rank_mean_pick'][0, 0], 1)
                self.assertIn('hy_motion_mean_removed', cases)
