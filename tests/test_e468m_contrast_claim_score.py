import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import contrast_claim_score as score


def fixture():
    code = np.array([[2, 0, 1, 3], [0, 0, 1, 1], [2, 0, 1, 3], [0, 0, 1, 1]])
    local = np.full((*code.shape, 4), -1, np.int8)
    local[..., 0] = (code >= 2)
    panel = dict(code=code, component=np.repeat([2, 7], 2), contact=np.zeros_like(code, bool),
                 masks_active=np.tile([True, False, False, False], (4, 1)),
                 fold=np.arange(4), local=local, swap=np.array([[0, 0, 1, 0], [2, 0, 3, 0]]),
                 alt=np.array([[0, 0, 0, 1], [2, 0, 2, 1], [2, 2, 2, 1]]))
    panel.update({k: np.empty((0, 4), int) for k in ('same', 'reverse', 'release')})
    pick = np.zeros((3, *code.shape), np.int64)
    pick[:, :, 1] = -1
    rows = dict(fixed=np.full(pick.shape, -5., np.float32), pick=pick)
    panel['m4'] = score.cs.ms.probability(rows['fixed'])
    panel['stable'] = np.broadcast_to(np.where(code % 2, .9, .01), pick.shape)
    blank = np.zeros((*pick.shape, 3), np.float32)
    blank[..., 0] = 1.
    for mode in score.MODES:
        prob = blank.copy()
        if mode == 'paired':
            prob[:, ::2, 0, 1] = np.array([.4, .4, 1.])[:, None]
            prob[..., 0] -= prob[..., 1]
        rows[mode+'_prob'] = prob
        rows[mode+'_blank'] = blank.copy()
    panel['reference'] = panel['stable']
    return panel, rows


class ContrastScore(unittest.TestCase):
    def test_replay_includes_blank_and_unavailable(self):
        _, rows = fixture()
        args = (rows['pick'], rows['fixed'], rows['repeat_prob'], rows['repeat_blank'])
        self.assertEqual(score.validate(rows, *args)['prob'], [0., 0., 0.])
        for key in ('repeat_prob', 'repeat_blank'):
            altered = rows[key].copy()
            altered[1, 0, 0] = [.8, 0., .2]
            with self.assertRaisesRegex(ValueError, 'content replay'):
                score.validate({**rows, key: altered}, *args)
        rows['action_prob'][0, 0, 1] = [.8, .2, 0.]
        with self.assertRaisesRegex(ValueError, 'without nomination'):
            score.validate(rows, *args)

    def test_only_true_fixed_negative_units(self):
        panel, rows = fixture()
        positive, _ = score.cs.truth(panel, rows['pick'])
        raw = score.intervene(0., rows['repeat_prob'], rows['repeat_blank'], positive)
        row = {k: v.mean(0) for k, v in raw.items()}
        values = score.metrics(panel, row, row['risk'], True)
        self.assertEqual(len(values['alt_both'][0]), 2)
        self.assertEqual(len(values['brier'][0]), 8)
        self.assertEqual(values['brier'][1].mean(), .25)
        self.assertEqual(values['active_miss'][1].sum(), 2)
        self.assertNotIn('dual_miss', values)
        self.assertNotIn('miss', values)

    def test_interventions_keep_seed_specific_sites(self):
        fixed = np.array([.1, .2, .3])[:, None, None]
        prob = np.array([[.3, .7, 0.], [.6, .4, 0.], [.7, .3, 0.]])[:, None, None]
        blank = np.broadcast_to([1., 0., 0.], prob.shape)
        hit = np.array([True, False, True])[:, None, None]
        row = score.intervene(fixed, prob, blank, hit)
        np.testing.assert_allclose(row['risk'].ravel(), [.73, .52, .51])
        np.testing.assert_allclose(row['only'].ravel(), [.73, .2, .51])
        np.testing.assert_allclose(row['removed'].ravel(), [.1, .52, .3])
        self.assertNotAlmostEqual(row['risk'].mean(), 1.-(1.-fixed.mean())*prob[..., 0].mean())

    def test_archive_checkpoint_scoring_and_component_changes(self):
        panel, rows = fixture()
        positive, known = score.cs.truth(panel, rows['pick'])
        saved = dict(hy_pick=rows['pick'], hy_fixed=rows['fixed'], hy_positive=positive,
                     hy_known=known, hy_content_prob=rows['repeat_prob'],
                     hy_content_blank=rows['repeat_blank'])
        train = dict(files={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'out'
            out.mkdir()
            np.savez(root/'cases.npz', **saved)
            for i, seed in enumerate(score.SEEDS):
                path = root/f'hy_{seed}.npz'
                np.savez(path, **{k: v[i] for k, v in rows.items()})
                train['files'][path.name] = score.digest(path)
                for k in range(4):
                    path = root/f'hy_{seed}_{k}.pt'
                    torch.save(dict(arm='hy', seed=seed, fold=k, test=[k],
                                    train=np.flatnonzero(panel['fold'] != k).tolist()), path)
                    train['files'][path.name] = score.digest(path)
            args = ('fit', train, dict(pin='pin', order='order'), panel, {})
            with patch.object(score, 'inputs', return_value=args), patch.object(score, 'ARMS', ('hy',)), \
                    patch('builtins.print'):
                score.main(out, root, root, None)
            report = json.loads((out/'done.json').read_bytes())
            methods = report['methods']
            self.assertEqual(methods['stable']['hy']['paired']['6801']['micro']['active_miss'], 2)
            self.assertEqual(methods['stable']['hy']['paired']['mean']['micro']['active_miss'], 0)
            self.assertEqual(methods['stable']['hy']['paired']['mean']['micro']['active_decisive'], 2)
            self.assertEqual(methods['stable']['hy']['paired']['mean']['micro']['swap_both'], 2)
            self.assertEqual(methods['m4']['hy']['paired']['mean']['micro']['fixed_miss'], 6)
            self.assertEqual(report['denominators']['activity']['brier']['n'], 8)
            diff = report['paired']['activity']['hy']['paired']['mean']
            self.assertEqual(diff['active_miss']['by_component']['gain'], [1, 1])
            self.assertEqual(diff['swap_both']['gain'], 2)
            with np.load(out/'cases.npz') as cases:
                self.assertIn('stable_hy_paired_removed', cases)
                self.assertIn('activity_hy_repeat_risk', cases)
                self.assertIn('m4_hy_history_only', cases)
