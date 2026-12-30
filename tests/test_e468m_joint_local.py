import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import joint_local as jl, joint_target, signature_fit


def simple_panel():
    bits = np.array([[[0, 0, 1, 1], [0, 1, 0, 1]]], bool)
    return jl.panel(bits, np.array([[1, 0]]), np.ones((1, 4), bool))


class TestJointLocal(unittest.TestCase):
    def test_dependence_changes_joint_at_fixed_marginals(self):
        p = simple_panel()
        for w, target in [([.5, 0., 0., .5], [1.5, 1., .5]),
                          ([0., .5, .5, 0.], [.5, 0., .5])]:
            result, sites, groups = jl.summarize(p, np.array([w]), np.array([9]))
            np.testing.assert_allclose(result['pairs']['all'], target)
            self.assertEqual(result['per_bit'][2], target[0]/2)
            self.assertEqual(result['per_bit'][3], target[0]/2)
            self.assertEqual(sites[0, 0], .5)
            np.testing.assert_allclose(groups[0, 0], target)
            self.assertEqual(result['pairs']['states3'], [None]*3)
        # All four outcomes are geometrically possible regardless of learned zero weights.
        self.assertEqual(jl.coverage(p)['groups']['states4']['outcomes'], [0, 0, 1, 0])

    def test_unreachable_truth_is_counted_and_scored(self):
        bits = np.repeat(simple_panel().bits, 3, axis=0)
        avail = np.array([[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]], bool)
        p = jl.panel(bits, np.array([[1, 0], [1, 0], [0, 1]]), avail)
        np.testing.assert_array_equal(p.states, [4, 3, 2])
        stats = jl.coverage(p)['groups']
        self.assertEqual(stats['all']['unreachable'], 2)
        self.assertEqual(stats['different']['pairs'], 3)
        self.assertEqual(stats['different_states3']['unreachable'], 1)
        self.assertEqual(stats['different_states_le2']['unreachable'], 1)
        weights = np.array([[.25, .25, .25, .25], [.5, 0., 0., .5], [.5, 0., 0., .5]])
        result, _, _ = jl.summarize(p, weights, np.array([0, 1, 1]))
        self.assertEqual(result['pairs']['unreachable'], [1.5, 1., .5])
        self.assertEqual(result['pairs']['all'][0], (1.5+1.5+.75)/3)
        with self.assertRaisesRegex(ValueError, 'weights'):
            jl.errors(p, np.full((3, 4), .25))

    def test_known_disagreement_only_and_singleton(self):
        bits = np.array([[[0,1], [1,0], [1,1]], [[1,0], [0,0], [0,0]]], bool)
        p = jl.panel(bits, np.array([[0, -1, 0], [-1, 1, 0]]), np.ones((2, 2), bool))
        counts = jl.coverage(p)
        self.assertEqual((counts['k0'], counts['k1'], counts['bits']), (1, 1, 1))
        self.assertEqual(counts['groups']['all']['pairs'], 0)
        result, sites, _ = jl.summarize(p, np.array([[.25,.75], [.5,.5]]), np.array([0, 1]))
        self.assertEqual(result['per_bit'], [.5625, 0., .5625, .5625])
        self.assertEqual(result['component_joint'], [.5625, None])
        self.assertEqual(result['pairs']['all'], [None]*3)
        np.testing.assert_array_equal(sites[1], 0.)

    def test_full_k_used_even_in_subset(self):
        bits = np.array([[[0,1], [1,0], [1,0]], [[0,1], [1,0], [1,0]]], bool)
        y = np.array([[0, 1, 1], [0, 1, -1]])
        p = jl.panel(bits, y, np.ones((2, 2), bool))
        stats = jl.coverage(p)
        self.assertEqual(stats['groups']['all']['pairs'], 4)
        self.assertEqual(stats['groups']['all']['weight'], 2.5)
        self.assertEqual(stats['groups']['different']['weight'], 2.)
        # First centre's two unequal pairs each have weight .5, second's lone pair has 1.
        result, sites, _ = jl.summarize(p, np.eye(2), np.array([0, 0]))
        self.assertEqual(result['pairs']['different'], [1., 0., 1.])
        self.assertEqual(result['per_bit'], [.4, 0., .4, .4])
        np.testing.assert_array_equal(sites[1], [2., 0., 2., 2.])

    def test_matches_training_loss_and_action_order(self):
        rng = np.random.default_rng(104)
        bits = rng.random((11, 9, 5)) > .5
        labels = rng.integers(-1, 2, (11, 9), dtype=np.int8)
        available = rng.random((11, 5)) > .25
        available[:, 0] = True
        probs = rng.random((11, 5))*available
        weights = (probs/probs.sum(1, keepdims=True)).astype(np.float32)
        bank = SimpleNamespace(gap=torch.tensor(np.where(bits, -.01, 0.))[:, :, None],
                               available=torch.tensor(available)[:, None])
        ref, count, _ = joint_target.objective(bank, torch.tensor(weights)[:, None],
                                                torch.tensor(labels)[..., None])
        for order in (np.arange(9), rng.permutation(9)):
            p = jl.panel(bits[:, order], labels[:, order], available)
            result, _, _ = jl.summarize(p, weights, np.arange(11))
            self.assertEqual(jl.coverage(p)['bits'], int(count))
            self.assertAlmostEqual(result['per_bit'][3], ref.item(), places=6)
            self.assertAlmostEqual(result['per_bit'][2], ref.item(), places=6)

    def test_mean_before_score_archive_and_frozen_source(self):
        p = simple_panel()
        bank = SimpleNamespace(gap=torch.tensor(np.where(p.bits, -.01, 0.))[:, :, None],
                               available=torch.ones((1, 1, 4), dtype=torch.bool),
                               valid=torch.ones((1, 1), dtype=torch.bool))
        active = np.ones((1, 1), bool)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            old, model = base/'old', base/'model'
            meta = [dict(files={}, public='public', site='site') for _ in range(2)]
            for version, folder in enumerate((old, model)):
                folder.mkdir()
                for j, seed in enumerate(jl.local.SEEDS):
                    w = torch.zeros((1, 1, 4))
                    w[0, 0, 2 if version or j > 0 else 1] = 1.
                    src = torch.zeros((1, 1))
                    path = folder/f'signature_{seed}.npz'
                    support = signature_fit.score(bank, src, w)
                    np.savez(path, weights=w.numpy(), source=src.numpy(), support=support.numpy(),
                             fixed=np.zeros((1, 2), np.float32))
                    meta[version]['files'][path.name] = jl.digest(path)
            inputs = 'pin', meta, bank, active, p.label[..., None], np.array([7])
            with patch.object(jl, 'inputs', return_value=inputs), \
                    patch.object(jl, 'JOINT_ARMS', ('signature',)), patch('builtins.print'):
                jl.main(base, model, None, None, old)
            doc = json.loads((base/'done.json').read_text())
            mean = doc['methods']['signature']['mean']
            self.assertEqual(mean['m12']['per_bit'][2], 0.)
            self.assertAlmostEqual(mean['m11b']['per_bit'][2], 1./9)
            with np.load(base/'joint_local.npz') as saved:
                self.assertAlmostEqual(saved['signature_mean_m11b_sites'][0, 2], 2./9)
                np.testing.assert_array_equal(saved['truth'], [2])
            with np.load(path) as values:
                changed = dict(values)
            changed['source'] += 1.
            changed['support'] = signature_fit.score(bank, torch.tensor(changed['source']),
                                                      torch.tensor(changed['weights'])).numpy()
            np.savez(path, **changed)
            meta[1]['files'][path.name] = jl.digest(path)
            bits = (bank.gap < -.001).numpy()
            with self.assertRaisesRegex(ValueError, 'frozen identity'):
                list(jl.predictions(old, model, meta, bank, active, bits, 'signature'))
