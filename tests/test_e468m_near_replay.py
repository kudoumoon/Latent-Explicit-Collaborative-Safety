from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.E4_68M_relations import near_replay as nr, witness_pool


def fixture():
    rng = np.random.default_rng(6815)
    active = np.array([[False, True, True, False], [True, False, True, True]])
    n, s = active.shape
    normal = np.zeros((n, s, 3))
    normal[..., 0] = 1.
    plane = np.tile(np.diag([1., 1., 0.]), (n, 1, 1))
    motion = rng.normal(0., .25, (n, 3, s, 3))
    point = rng.normal(0., .3, (n, s, 3))
    action = rng.normal(0., .4, (n, 6, 3))
    action[..., 2] = 0.
    v = SimpleNamespace(normal=normal, plane=plane, point=point, action=action,
                        motion={'normal': motion}, mask={'normal': np.ones_like(active)})
    quantiles = np.sort(rng.normal(0., .4, (n, 2, s, 9)), axis=-1).astype(np.float32)
    return v, active, rng.normal(size=motion.shape), quantiles


class NearReplay(unittest.TestCase):
    def test_only_verified_clock_and_normal(self):
        v, active, past, _ = fixture()
        old = v.motion['normal'].copy()
        after = nr.replace42(v, active, past)
        np.testing.assert_array_equal(after[:, :2], old[:, :2])
        np.testing.assert_array_equal(after[:, 2][~active], old[:, 2][~active])
        np.testing.assert_array_equal(after[..., 1:], old[..., 1:])
        np.testing.assert_allclose(after[:, 2, :, 0][active], (past[:, 2]-v.point)[active, 0])
        np.testing.assert_array_equal(old, v.motion['normal'])
        v.mask['normal'][0, 1] = False
        with self.assertRaisesRegex(ValueError, 'coverage'):
            nr.replace42(v, active, past)

    def test_sparse_sweep_matches_two_full_diagonals(self):
        v, active, past, q = fixture()
        # Only the corrected near segment crosses the stationary capsule here.
        v.point[0, 1] = [1., 0., 0.]
        v.motion['normal'][0, :, 1] = 0.
        v.action[0, 0] = 0.
        q[0, :, 1] = 0.
        past[0, 2, 1] = [2., 0., 0.]
        after = nr.replace42(v, active, past)
        bits = nr.sweep(v, active, after, q)
        self.assertTrue((bits[0] != bits[1]).any())
        xyz, plane, action, normal = [torch.tensor(a, dtype=torch.float32)
                                      for a in (v.point, v.plane, v.action, v.normal)]
        bank = witness_pool.tb.Bank(*([xyz]*7), xyz, plane, action)
        for mode, disp in enumerate((v.motion['normal'], after)):
            gaps = witness_pool.diagonal(bank, normal, torch.tensor(disp, dtype=torch.float32),
                                         torch.from_numpy(q))
            reference = (gaps < -.001).transpose(1, 2).numpy()[active]
            np.testing.assert_array_equal(bits[mode], reference)
        with self.assertRaisesRegex(ValueError, 'OOF quantiles'):
            nr.sweep(v, active, after, q[..., ::-1])

    def test_unedited_scores_and_fail_closed_replay(self):
        active = np.array([[False, True, True]])
        grid = np.zeros((1, 2, 3, 9), bool)
        grid[0, 0, 0, 2] = True
        grid[0, 1, 1, 1:4] = True
        old = grid.swapaxes(1, 2)[active]
        new = old.copy()
        new[1, 1, :3] = True
        new[0, 1] = False
        support = grid.mean(-1, dtype=np.float32)*.5
        support[0, 0, 0] += 1.e-8
        row = dict(support=support, source=np.zeros_like(active, dtype=np.float32))
        changed, replay, audit = nr.replace_support(row, active, grid, old, new)
        np.testing.assert_allclose(replay, support.max(-1), rtol=0, atol=1.e-6)
        np.testing.assert_array_equal(changed[..., 0], support[..., 0])
        self.assertAlmostEqual(changed[0, 1, 2], 1/6)
        self.assertEqual(changed[0, 1, 1], 0.)
        self.assertEqual([audit[k] for k in ('changed', 'added', 'lost')], [2, 1, 1])
        with self.assertRaisesRegex(ValueError, 'diagonal replay'):
            nr.replace_support(row, active, grid, new, new)
        support[0, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'support replay'):
            nr.replace_support(row, active, grid, old, new)
        with self.assertRaisesRegex(ValueError, 'risk replay'):
            nr.verify_risk(np.array([.4999999]), np.array([.5]))

    def test_component_counts_preserve_opposing_changes(self):
        rows = np.array([0, 0, 1])
        old = {k: (rows, np.array([True, False, False])) for k in nr.PAIRED}
        new = {k: (rows, np.array([False, True, True])) for k in nr.PAIRED}
        delta = nr.paired(new, old, np.array([2, 5]))
        self.assertEqual(delta['active_miss']['by_component'], dict(gain=[1, 0], loss=[1, 1]))
        self.assertEqual(delta['active_decisive']['by_component'], dict(gain=[1, 1], loss=[1, 0]))

    def test_checkpoint_fold_and_readout(self):
        fold = np.arange(4)
        row = dict(weight=fold.astype(float), bias=-np.ones(4), fixed=np.zeros((4, 2), np.float32),
                   support=np.ones((4, 2, 4), np.float32))
        meta = dict(files={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k in range(4):
                path = root/f'hy_6801_{k}.pt'
                law = dict(weight=torch.tensor([[k], [1.]], dtype=torch.float64),
                           bias=torch.tensor([-1., .5], dtype=torch.float64))
                torch.save(dict(arm='hy', fold=k, seed=6801, test=[k],
                                train=fold[fold != k].tolist(), laws={'rank': law}), path)
                meta['files'][path.name] = nr.digest(path)
            laws = nr.laws(root, meta, 'hy', 6801, fold, row)
            row['risk'] = nr.qs.risk(row['support'].max(-1), row['fixed'], laws)
            read = nr.ws.audit(row, np.ones_like(row['support']))
            self.assertTrue(np.all(np.diff(read['full'], axis=0) > 0.))
            row['weight'][1] = 2.
            with self.assertRaisesRegex(ValueError, 'rank fold law'):
                nr.laws(root, meta, 'hy', 6801, fold, row)
