import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68M_relations import signature_fit, signature_local as local


class TestLocalSignatures(unittest.TestCase):
    def test_all_known_bits_and_centre_denominators(self):
        label = np.array([[1, 0, -1], [0, 1, 1], [-1, -1, -1]])
        mass = np.array([[.5, .25, 1.], [1., 1., 1.], [1., 0., .5]])
        disputed = np.array([[1, 1, 1], [0, 0, 0], [0, 1, 1]], bool)
        result, parts, fields = local.summarize(label, mass, disputed, np.array([8, 4, 8]))
        total = result['all']
        self.assertEqual((total['n'], total['positive'], total['negative']), (5, 3, 2))
        self.assertEqual((total['centres'], total['matched'], total['ties']), (2, 1, 1))
        self.assertEqual((total['positive_centres'], total['positive_matched']), (2, 1))
        self.assertEqual((total['missed'], total['false']), (0, 1))
        self.assertAlmostEqual(total['brier'], (1.+.25+.0625)/5)
        self.assertAlmostEqual(total['positive_brier'], .25/3)
        self.assertAlmostEqual(total['negative_brier'], (1.+.0625)/2)
        self.assertAlmostEqual(total['centre_brier'], ((.25+.0625)/2+1./3)/2)
        self.assertAlmostEqual(result['disputed']['brier'], .3125/2)
        self.assertAlmostEqual(result['constant']['brier'], 1./3)
        np.testing.assert_array_equal(parts[:, :, fields.index('centres')], [[1,1], [1,0], [0,1]])

    def test_empty_scope_is_unmeasured_and_unknown_is_not_negative(self):
        label = np.array([[0, -1], [-1, -1]])
        result, _, _ = local.summarize(label, np.ones_like(label), np.zeros_like(label, bool),
                                       np.array([2, 3]))
        self.assertEqual(result['all']['false'], 1)
        self.assertIsNone(result['all']['positive_brier'])
        self.assertEqual(result['disputed']['centres'], 0)
        self.assertIsNone(result['disputed']['brier'])
        self.assertIsNone(result['disputed']['centre_brier'])

    def test_audit_checks_nonpeak_and_zero_support(self):
        bits = np.array([[[[True, False], [True, False], [False, False]]]])
        valid = np.ones((1, 3), bool)
        available = np.ones((1, 3, 2), bool)
        weights = np.array([[[1, 0], [.75, .25], [.5, .5]]], np.float32)
        source = np.zeros_like(valid, dtype=np.float32)
        stored = np.array([[[.5, .375, 0.]]], np.float32)
        def verify(row):
            return local.reconstruct(bits, available, valid, weights, source, row, 'signature')
        mass, audit = verify(stored)
        np.testing.assert_array_equal(mass, [[[1., .75, 0.]]])
        self.assertEqual(audit['max_peak_delta'], 0.)
        for index, value in [(0, .51), (1, .38), (2, 1.e-12)]:
            changed = stored.copy()
            changed[0, 0, index] = value
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'support mismatch'):
                verify(changed)
        weights[0, 0] *= .9
        with self.assertRaisesRegex(ValueError, 'path sum'):
            verify(stored)

    def test_normal_control_cannot_borrow_an_unavailable_path(self):
        bits = np.ones((1, 1, 1, 5), bool)
        available = np.ones((1, 1, 5), bool)
        available[..., 2] = False
        valid = np.ones((1, 1), bool)
        weights = np.zeros_like(available, np.float32)
        source = np.zeros((1, 1), np.float32)
        stored = np.zeros((1, 1, 1), np.float32)
        out, _ = local.reconstruct(bits, available, valid, weights, source, stored, 'normal')
        self.assertEqual(out.item(), 0.)
        weights[..., 2] = 1.
        with self.assertRaisesRegex(ValueError, 'invalid path'):
            local.reconstruct(bits, available, valid, weights, source, stored, 'normal')

    def test_fp32_tie_is_reported_without_rounding_the_raw_weights(self):
        gap = torch.tensor([[[[-.01, -.01, 1.]]]])
        bank = SimpleNamespace(gap=gap, available=torch.ones(1, 1, 3, dtype=torch.bool),
                               valid=torch.ones(1, 1, dtype=torch.bool))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/f'signature_{local.SEEDS[0]}.npz'
            w = np.array([[[.25, .25-2.**-26, .5]]], np.float32)
            np.savez(path, weights=w, source=np.zeros((1, 1), np.float32),
                     support=np.full((1, 1, 1), .25, np.float32))
            meta = dict(files={path.name:local.digest(path)})
            mask = np.ones((1, 1), bool)
            with patch('builtins.print'):
                _, mass, audit = next(local.predictions(folder, meta, bank, 'signature', mask, mask))
            self.assertLess(mass.item(), .5)
            self.assertEqual(audit['fp32_changed_known'], 1)

    def test_replay_seed_mean_before_threshold_and_archive(self):
        gap = torch.tensor([[[[-.002, 0.]], [[-.001, -.001]], [[1., -1.]]]])
        bank = SimpleNamespace(gap=gap, available=torch.ones(1, 1, 2, dtype=torch.bool),
                               valid=torch.ones(1, 1, dtype=torch.bool))
        label = np.array([[[1], [0], [-1]]])
        active = np.array([[True]])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(files={}, public='public')
            for seed, probability in zip(local.SEEDS, (1., .25, .25), strict=True):
                name = f'signature_{seed}.npz'
                w = torch.tensor([[[probability, 1.-probability]]])
                source = torch.tensor([[-3.]])
                support = signature_fit.score(bank, source, w)
                np.savez(folder/name, weights=w.numpy(), source=source.numpy(), support=support.numpy())
                meta['files'][name] = local.digest(folder/name)
            inputs = meta, bank, active, label, np.array([7])
            with patch.object(local, 'inputs', return_value=inputs), \
                    patch.object(local, 'ARMS', ('signature',)), patch('builtins.print'):
                local.main(folder, folder, None, None)
            meta = json.loads((folder/'done.json').read_text())
            result = meta['methods']['signature']
            self.assertEqual(result['mean']['all']['matched'], 1)
            self.assertEqual(result['mean']['all']['brier'], .125)
            self.assertEqual(result['mean']['disputed']['ties'], 1)
            self.assertEqual(result['mean']['constant']['brier'], 0.)
            self.assertEqual(result['6802']['all']['matched'], 0)
            self.assertEqual(meta['unresolved'], 1)
            self.assertEqual(meta['mean_all_by_component']['signature'], dict(brier=[.125], matched=[1]))
            with np.load(folder/'local.npz') as data:
                np.testing.assert_array_equal(data['signature_mean_mass'], [[.5, 0., .5]])
                np.testing.assert_array_equal(data['ids'], [7])
                self.assertEqual(data['signature_mean_totals'].shape[:2], (3, 1))
