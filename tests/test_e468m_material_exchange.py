"""Synthetic CPU checks for M7c. No real observations or HY execution."""
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68G_relations.surface import View
from experiments.E4_68M_relations import material_exchange as ex


def fixture():
    xyz = torch.tensor([[.4, .4, 0.], [.4, -.38, .1], [.1, .8, 0.], [.6, 0., .9],
                        [.4, 0., 0.]]).repeat(6, 1, 1, 1)
    valid = torch.ones(6, 1, 5, dtype=torch.bool)
    valid[:, :, 4] = False
    valid[3:, :, 3] = False
    plane = torch.diag(torch.tensor([1., 1., 0.])).repeat(6, 1, 1)
    actions = torch.tensor([[.3, 0., 0.], [0., 0., 0.], [.8, 0., 0.], [-.8, 0., 0.],
                            [0., .8, 0.], [.8, 0., 0.]]).repeat(6, 1, 1)
    frame = View(xyz, valid, plane, actions, torch.zeros(6, 6))
    active = np.zeros((6, 5), bool)
    active[:, 0] = True
    active[3:, 1] = True  # second triple has only one background site
    code = np.zeros((6, 6), int)
    code[::3, 2] = 2
    contact = np.zeros_like(code, bool)
    contact[1, 3] = contact[3:, 3:5] = True
    swap = np.array([[0, 2, 1, 2], [3, 2, 4, 2], [0, 2, 2, 2], [3, 2, 5, 2]])
    fold = np.arange(6)//3
    return frame, (active, swap, code, contact, fold+4, fold)


def synthetic(frame, p, seed):
    gen = torch.Generator().manual_seed(seed)
    source = torch.randn((6, 5), generator=gen)
    source[:, -1] = 100.  # invisible, must never dominate
    motion = torch.randn((6, 3, 5, 3), generator=gen)*.2
    fixed = torch.randn((2, 6), generator=gen).repeat_interleave(3, 0)
    gap = ex.distances(frame, motion)
    support = ex.concern(source, gap, frame.valid[:, -1])
    fitted = {k: dict(weight=torch.tensor([[1.+k], [.5]], dtype=torch.float64),
                      bias=torch.tensor([2., -1.+k], dtype=torch.float64)) for k in (0, 1)}
    outputs = [ex.readout(support[3*k:3*k+3].amax(-1, keepdim=True), fixed[3*k:3*k+3], fitted[k])
               for k in fitted]
    arrays = {key: torch.cat([row[key] for row in outputs]).numpy() for key in outputs[0]}
    arrays.update(source=source.numpy(), motion=motion.numpy(), support=support.numpy(),
                  fixed=fixed.numpy())
    return arrays, fitted


def save(root, frame, panel):
    files = {}
    for seed in ex.ms.SEEDS:
        data, fitted = synthetic(frame, panel, seed)
        path = root/f'material_{seed}.npz'
        np.savez(path, **data)
        files[path.name] = ex.digest(path)
        for k, law in fitted.items():
            path = root/f'material_{seed}_{k}.pt'
            torch.save(dict(arm='material', seed=seed, fold=k,
                            train=np.flatnonzero(panel['fold'] != k).tolist(),
                            test=np.flatnonzero(panel['fold'] == k).tolist(),
                            readout=dict(material=law)), path)
            files[path.name] = ex.digest(path)
    return dict(files=files)


class TestMaterialExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_optimal_distinct_controls_ignore_invalid_and_reject_partial(self):
        distance = np.array([.4, .6, .45, .1, 1.5, .6])
        active = np.arange(6) < 2
        valid = np.arange(6) < 5
        ids = ex.match(distance, active, valid)
        optimum = min(abs(distance[:2]-distance[list(p)]).sum()
                      for p in permutations([2, 3, 4], 2))
        self.assertAlmostEqual(abs(distance[:2]-distance[ids[:2]]).sum(), optimum)
        self.assertEqual(ids.tolist(), [3, 2, -1, -1, -1, -1])
        self.assertTrue((ex.match(distance, active, np.arange(6) < 3) == -1).all())
        with self.assertRaisesRegex(ValueError, 'matching sites'):
            ex.match(distance, active, np.arange(6) < 1)

    def test_eligibility_terminal_identity_and_other_actions(self):
        frame, args = fixture()
        p = ex.panel(frame, *args)
        counts = ex.coverage(p)
        self.assertEqual(counts['insufficient'], 2)
        self.assertEqual(counts['matched'], 2)
        self.assertEqual(counts['other'], 2)
        self.assertEqual(counts['missing_other'], 2)
        self.assertEqual(p['assignment'][0, 0], 1)
        self.assertEqual(p['pair'].tolist(), [0, 1, 2, 3, 0, 2])
        self.assertEqual(p['action'].tolist(), [2, 2, 2, 2, 4, 3])
        self.assertEqual(ex.select(p, 'control_source').tolist(), [0, 2, 4, 5])
        args[0][:3] = False
        missing = ex.panel(frame, *args)
        self.assertEqual(ex.coverage(missing)['no_active'], 2)
        self.assertEqual(ex.select(missing, 'active_motion').tolist(), [1, 3])
        self.assertIsNone(ex.coverage(missing)['mae_m'])
        frame.xyz[2, 0, 0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'terminal geometry'):
            ex.panel(frame, *args)

    def test_reuse_agrees_with_direct_motion_and_logit_transplant(self):
        frame, args = fixture()
        p = ex.panel(frame, *args)
        data, laws = synthetic(frame, p, 135)
        source, motion, support, fixed = (torch.from_numpy(data[k])
                                          for k in ('source', 'motion', 'support', 'fixed'))
        values = ex.exchange(p, source, ex.distances(frame, motion), support, fixed, laws)
        self.assertEqual(len(values), 8)
        for version, scores in values.items():
            for row, result in zip(ex.select(p, version), scores, strict=True):
                pair, a = p['pair'][row], p['action'][row]
                h, _, k, _ = p['swap'][pair]
                ids = [h, k]
                x, y = source[ids], motion[ids]
                if version == 'whole':
                    x, y = x.flip(0), y.flip(0)
                elif version != 'base':
                    site, field = version.split('_')
                    edit = p[site][pair]
                    if field in ('source', 'both'):
                        x[:, edit] = x.flip(0)[:, edit]
                    if field in ('motion', 'both'):
                        y[:, :, edit] = y.flip(0)[:, :, edit]
                distance = ex.distances(frame.subset(ids), y)
                log = ex.concern(x, distance, frame.valid[ids, -1])
                direct = ex.readout(log.amax(-1, keepdim=True), fixed[ids], laws[p['fold'][h]])
                expected = torch.stack([direct[q][:, a] for q in ex.OUTCOMES], -1).numpy()
                np.testing.assert_allclose(result, expected, atol=1.e-6, rtol=0, err_msg=version)
        np.testing.assert_allclose(values['whole'], values['base'][:, ::-1], atol=1.e-6)

    def test_magnitudes_exclude_unmatched_and_compare_vectors(self):
        frame, args = fixture()
        p = ex.panel(frame, *args)
        source = np.zeros((6, 5))
        motion = np.zeros((6, 3, 5, 3))
        source[0, 1], source[3, 1] = -2., 1.e4
        motion[0, 1, 0] = [3., 4., 0.]
        expected = np.array([[[0., 5./3], [2., 0.]]]*2)
        np.testing.assert_allclose(ex.magnitudes(p, source, motion), expected)

    def test_direction_alarm_exchange_and_denominators(self):
        before = np.array([[.5, .1], [.2, .9], [.1, .2], [.6, .7]])
        after = np.array([[.1, .8], [.8, .3], [.4, .1], [.2, .2]])
        m = ex.impact(before, after, np.array([1, 1, 1, 2]))
        self.assertAlmostEqual(m['drop']['mean'], (-.5-.1)/4)
        self.assertEqual([m[k] for k in ('correct_before', 'correct_after', 'correct_to_reversed',
                                        'lost', 'gained', 'any_change', 'exchanged')],
                         [1, 1, 1, 1, 1, 3, 2])
        self.assertEqual(ex.spillover(before, after)['added'], 2)
        with self.assertRaisesRegex(ValueError, 'alarm drift'):
            ex.verify(np.array([.5]), np.array([.499999]), 'threshold')

    @patch.object(ex.ms.score, 'SHAPE', (6, 6))
    @patch.object(ex.ms.score, 'SIZE', 5)
    @patch.object(ex, 'ARMS', ('material', 'static'))
    @patch('builtins.print')
    def test_sealed_predictions_folds_probabilities_and_private_arrays(self, _print):
        frame, args = fixture()
        p = ex.panel(frame, *args)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = save(root, frame, p)
            reports, files, drift = ex.evaluate(root, root, meta, frame, p)
            json.dumps((ex.coverage(p), reports, files, drift), allow_nan=False)
            self.assertEqual(set(files), {'panel.npz', 'material.npz'})
            self.assertTrue(all(ex.digest(root/k) == v for k, v in files.items()))
            risk = reports['material']['risk']
            self.assertEqual(risk['active_both']['primary']['n'], 4)
            self.assertEqual(risk['drop_difference']['motion']['n'], 2)
            self.assertEqual(risk['control_source']['other']['endpoints'], 4)
            with np.load(root/'material.npz') as z:
                scores = z['active_motion'].mean(0, dtype=float)[:4, :, 1]
                base = z['base'].mean(0, dtype=float)[:4, :, 1]
                net = z['control_motion'].mean(0, dtype=float)[:2, :, 1]-scores[[0, 2]]
                self.assertAlmostEqual(risk['drop_difference']['motion']['mean'],
                                       (net[:, 0]-net[:, 1]).mean())
                expected = ex.impact(base, scores, p['component'][p['swap'][:, 0]])
                self.assertEqual(risk['active_motion']['primary'], expected)
                np.testing.assert_allclose(z['original'], z['baseline'], atol=1.e-6)
            seed = ex.ms.SEEDS[0]
            path = root/f'material_{seed}.npz'
            arrays, _ = synthetic(frame, p, seed)
            arrays['support'][0, 0, 2] -= .04
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'prediction hash'):
                ex.replay(root, meta, 'material', seed, frame, p, {})
            meta['files'][path.name] = ex.digest(path)
            with self.assertRaisesRegex(ValueError, 'log support drift'):
                ex.replay(root, meta, 'material', seed, frame, p, {})
            with self.assertRaisesRegex(ValueError, 'cross-fold checkpoint'):
                ex.laws(root, meta, 'material', seed, 1-p['fold'])
