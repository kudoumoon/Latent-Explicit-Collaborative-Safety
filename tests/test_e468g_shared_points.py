"""G9 synthetic fixtures only. No training archive or model files are required."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68F_relations import targets
from experiments.E4_68G_relations import shared_points as sp


PAIRS = np.arange(2, 34).reshape(16, 2)


def example(width=0.):
    # Two different pixels in patch 7 impose opposite signed constraints.
    g = np.zeros((3, 34, 4))
    g[0, 2] = [.32, -.08, .16, 10.]
    return sp.SharedPoints(2, np.array([7, 7, 13, 15]), g - width, g + width, PAIRS,
                           np.array([True, True, True, False]))


class TestSharedLoss(unittest.TestCase):
    def test_asymmetric_intervals_against_scalar_four_cell_arithmetic(self):
        p = example()
        rng = np.random.default_rng(608)
        low = rng.uniform(-.2, .7, p.lower.shape)
        high = low + rng.uniform(0., .04, low.shape)
        p = replace(p, lower=low, upper=high)
        d = rng.uniform(.1, .9, sp.GRID)
        errors, signs = [], []
        for i, k in ((0, 1), (0, 2), (1, 2)):
            for a, b in PAIRS:
                for j in (7, 13):
                    err = []
                    for n in np.flatnonzero(p.patch == j):
                        lo = low[i, a, n] + low[k, b, n] - high[k, a, n] - high[i, b, n]
                        hi = high[i, a, n] + high[k, b, n] - low[k, a, n] - low[i, b, n]
                        guess = d[i, a, j] + d[k, b, j] - d[k, a, j] - d[i, b, j]
                        err.append(max(lo - guess, guess - hi, 0.))
                        if lo > 0 or hi < 0:
                            signs.append((guess > 0 and lo > 0) or (guess < 0 and hi < 0))
                    errors.append(np.mean(err))
        result = sp.point_stats(d, p)['double']
        self.assertAlmostEqual(result['mae_mm'], np.mean(errors) * 1000., 11)
        self.assertEqual((result['sign_n'], result['correct']), (len(signs), sum(signs)))

    def test_inverse_multiplicity_coverage_sign_and_zero(self):
        p = example()
        d = np.zeros(sp.GRID)
        d[:, :, 15] = np.nan  # no centre, must stay out of both errors
        s = sp.point_stats(d, p)
        json.dumps(s, allow_nan=False)
        self.assertEqual((s['points'], s['covered_points'], s['missing_patches']), (4, 3, 1))
        for kind, size in [('delta', 34), ('double', 16)]:
            result = s[kind]
            self.assertEqual((result['all_n'], result['n'], result['missing']),
                             (12 * size, 9 * size, 3 * size))
            self.assertEqual((result['sign_n'], result['ties'], result['correct'],
                              result['wrong'], result['zero_ties']), (6, 6, 0, 0, 6))
            self.assertAlmostEqual(result['mae_mm'], 1000 * .18 * 2 / (3 * size))
            self.assertEqual(result['mae_mm'], result['zero_mae_mm'])
            self.assertGreater(result['zero_all_mae_mm'], result['zero_mae_mm'])
            self.assertEqual(result['incompatible'], 2)
            self.assertAlmostEqual(result['incompatible_rate'], 2 / (3 * size * 2))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            d[1, 3, 13] = np.nan
            sp.point_stats(d, p)

    def test_interval_endpoints_use_all_four_errors(self):
        p = example(.03)
        (lo, hi), (dl, du) = p.bounds()
        np.testing.assert_allclose(lo[0, 2], p.lower[0, 2] - .03)
        np.testing.assert_allclose(hi[0, 2], p.upper[0, 2] + .03)
        self.assertAlmostEqual(dl[0, 0, 0], .20)
        self.assertAlmostEqual(du[0, 0, 0], .44)
        # The second pixel's -0.08 interval now includes zero in D but not delta.
        s = sp.point_stats(np.zeros(sp.GRID), p)
        self.assertEqual(s['double']['sign_n'], 4)
        self.assertEqual(s['delta']['sign_n'], 6)
        pointwise = p.upper + 1.
        pointwise[0, 2, 0] += .10
        s = sp.point_stats(pointwise, p, pointwise=True)
        self.assertEqual(s['double']['mae_mm'], 0.)
        self.assertGreater(s['delta']['mae_mm'], 0.)
        self.assertEqual(s['double']['correct'], 4)

    def test_additive_effect_cancels_in_double(self):
        p = example(.005)
        no_gap = replace(p, lower=np.zeros_like(p.lower), upper=np.zeros_like(p.upper))
        d = np.broadcast_to(np.arange(3)[:, None, None] + np.arange(34)[None, :, None],
                            sp.GRID).astype(float)
        s = sp.point_stats(d, no_gap)
        self.assertGreater(s['delta']['mae_mm'], 0.)
        self.assertEqual(s['double']['mae_mm'], 0.)
        exact = sp.point_stats(p.upper + .2, p, pointwise=True)
        self.assertEqual(exact['double']['mae_mm'], 0.)
        self.assertEqual(exact['double']['incompatible'], 2)
        self.assertEqual(exact['double']['n'], s['double']['n'])

    def test_float64_torch_matches_numpy_and_gradients(self):
        p = example(.001)
        d = np.zeros(sp.GRID)
        d[0, 2, [7, 13, 15]] = [.25, .08, 10.]
        s = sp.point_stats(d, p)
        self.assertEqual((s['double']['correct'], s['double']['wrong']), (4, 2))
        x = torch.tensor(d, dtype=torch.float64, requires_grad=True)
        cached = p.to('cpu', torch.float64)
        self.assertFalse(hasattr(cached, 'pixel_depth'))
        losses = sp.point_loss(x, cached)
        for value, name in zip(losses, ('delta', 'double')):
            self.assertAlmostEqual(value.item(), s[name]['loss'], places=13)
        sum(losses).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[..., 7].abs().sum().item(), 0.)
        self.assertEqual(x.grad[..., 15].abs().sum().item(), 0.)
        # A finite difference on the repeated patch checks its summed gradient.
        step = 1.e-6
        samples = []
        for sign in (-1, 1):
            trial = d.copy()
            trial[0, 2, 7] += sign * step
            r = sp.point_stats(trial, p)
            samples.append(r['delta']['loss'] + r['double']['loss'])
        self.assertAlmostEqual(x.grad[0, 2, 7].item(), (samples[1]-samples[0])/(2*step), 9)
        fp32 = sp.point_loss(x.detach().float(), p)
        self.assertAlmostEqual(fp32[1].item(), losses[1].item(), places=7)

    def test_missing_is_not_zero_and_invalid_inputs_are_rejected(self):
        p = example()
        missing = replace(p, covered=np.zeros(4, bool))
        s = sp.point_stats(np.full(sp.GRID, np.nan), missing)
        self.assertEqual(s['double']['n'], 0)
        self.assertIsNone(s['double']['mae_mm'])
        self.assertIsNone(s['double']['zero_mae_mm'])
        self.assertGreater(s['double']['zero_all_mae_mm'], 0.)
        json.dumps(s, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'no shared'):
            sp.point_loss(torch.zeros(sp.GRID), missing)
        with self.assertRaisesRegex(ValueError, 'point intervals'):
            replace(p, upper=p.lower - .01)
        with self.assertRaisesRegex(ValueError, 'equal ALT'):
            replace(p, pairs=PAIRS[::-1, ::-1])
        with self.assertRaisesRegex(ValueError, 'distance shape'):
            sp.point_stats(np.zeros(sp.GRID), p, pointwise=True)


def synthetic_pack(root, failure=None):
    """A single mock parent. A read of any other parent would fail on this manifest."""
    base = root / 'Sample_000006'
    for sub in ('metadata', 'actions', 'scoring/relations', 'scoring/object_poses',
                'scoring/instance_masks'):
        (base / sub).mkdir(parents=True)
    bank = np.zeros((34, 3))
    bank[2::2, 0] = bank[3::2, 1] = np.arange(1, 17) / 20
    np.save(base / 'actions/candidates.npy', bank)
    histories, requests = [], []
    instance = np.zeros((49, 360, 624), dtype=np.uint8)
    for i in range(3):
        h, request = f'h{i}', f'r{i}'
        histories.append(dict(parent_key='P', history_key=h, family='F3', split='train',
                              query_frame=48, request_key=request))
        keys = [f'key_{h}_{j}' for j in range(34)]
        requests.append(dict(history_key=h, request_key=request, candidates=[
            dict(dispatch_idx=j, bank_row=j, candidate_key=keys[j]) for j in reversed(range(34))]))
        txy = np.array([[48, 6, 6], [48, 9, 9], [48, 13, 1], [48, 25, 1], [48, 47, 1], [36, 1, 1]])
        local = np.zeros((6, 3))
        vel = bank[:, :2].copy()
        if i == 2:
            if failure == 'keys':
                keys.reverse()
            if failure == 'local':
                local[1, 0] = 2.e-6
            if failure == 'velocity':
                vel[2, 0] *= 2
            if failure == 'reversed':
                vel *= -1
            if failure == 'pixels':
                txy[1] = txy[0]
        y, x = txy[:4, 2], txy[:4, 1]
        instance[48, y, x] = 7
        if i == 2 and failure == 'instance':
            instance[48, 9, 9] = 2
        np.savez_compressed(base / f'scoring/instance_masks/{h}.npz', instance=instance)
        np.savez(base / f'scoring/object_poses/{h}.npz', active_id=7)
        np.savez(base / f'scoring/relations/{h}.npz', txy=txy, candidate_keys=keys,
                 source_flags=np.array([2, 3, 2, 2, 1, 2]), depth_m=np.ones(6),
                 part_local_m=local, at_decision_m=np.ones((6, 3)),
                 motion_speed_bound_m_s=np.full(6, i * .2), velocity_xy_m_s=vel,
                 synced_min_m=np.full((6, 34), .1 * i))
    (base / 'metadata/lineage.json').write_text(json.dumps(dict(histories=histories)))
    (base / 'actions/request.json').write_text(json.dumps(dict(requests=requests)))
    manifest = ''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n'
                       for p in sorted(base.rglob('*')) if p.is_file()).encode()
    (root / 'SHA256SUMS').write_bytes(manifest)
    actions = np.broadcast_to(bank, (39, 34, 3))
    valid = np.ones((39, 1560), bool)
    valid[:, 2] = False
    return sha256(manifest).hexdigest(), actions, valid


class TestSharedReader(unittest.TestCase):
    def test_whitelist_grid_and_coverage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            pin, actions, valid = synthetic_pack(root)
            with patch.object(targets, 'MANIFEST', pin):
                result = sp.load_points(root, [5], actions, valid)
                self.assertEqual(list(result), [5])
                p = result[5]
                self.assertEqual(p.lower.shape, (3, 34, 4))
                self.assertEqual(p.patch.tolist(), [0, 0, 1, 2])
                self.assertEqual(p.pixel_depth[2].tolist(), [13., 1., 1.])
                np.testing.assert_array_equal(p.pairs, PAIRS)
                self.assertEqual(p.covered.tolist(), [True, True, True, False])
                self.assertAlmostEqual(p.lower[2, 2, 1], .2 - (.4+.05)/3840 - 6.e-6)
                s = sp.point_stats(np.zeros(sp.GRID), p)
                self.assertEqual((s['center_pixels'], s['active_center_points'],
                                  s['other_center_points']), (1, 2, 1))
                file = root / 'Sample_000006/scoring/relations/h1.npz'
                file.write_bytes(b'bad hash')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    sp.load_points(root, [5], actions, valid)

    def test_reject_corrupted_identity_and_candidate_mapping(self):
        for fault, error in [('instance', 'active part'), ('keys', 'candidate dispatch'),
                             ('local', 'physical point'), ('velocity', 'candidate velocity'),
                             ('pixels', 'auxiliary pixels'), ('reversed', 'shared part')]:
            with self.subTest(fault=fault), TemporaryDirectory() as temp:
                root = Path(temp)
                pin, actions, valid = synthetic_pack(root, fault)
                with patch.object(targets, 'MANIFEST', pin), self.assertRaisesRegex(ValueError, error):
                    sp.load_points(root, [5], actions, valid)

    def test_split_and_seal_before_scoring(self):
        with TemporaryDirectory() as temp, patch.object(sp, 'load_points', return_value={}) as loader:
            file = Path(temp) / 'sealed.npz'
            file.write_bytes(b'synthetic')
            pin = sha256(file.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'sealed prediction'):
                sp.load_score_points(None, 1, None, None, file, 'broken')
            loader.assert_not_called()
            for fold in range(4):
                sp.load_train_points(None, fold, None, None)
                train = set(loader.call_args.args[1])
                sp.load_score_points(None, fold, None, None, file, pin)
                test = set(loader.call_args.args[1])
                self.assertEqual(test, set(range(fold, 13, 4)))
                self.assertEqual(train, set(range(13)) - test)
            for bad in (4, -1, True):
                with self.assertRaises(ValueError):
                    sp._fold(bad, True)

    def test_bad_parent_ids_are_rejected_before_access(self):
        with patch.object(sp, 'Pack') as pack:
            for bad in ([], [1, 1], [-1], [13], [True]):
                with self.assertRaisesRegex(ValueError, 'parent allow-list'):
                    sp.load_points(None, bad, None, None)
            pack.assert_not_called()

    def test_training_target_has_no_pixel_or_instance_metadata(self):
        p = replace(example(), pixel_depth=np.ones((4, 3)), center_active=np.ones((3, 4), bool))
        with patch.object(sp, 'load_points', return_value={2: p}):
            t = sp.load_train_points(None, 1, None, None)[2]
        self.assertIsNone(t.pixel_depth)
        self.assertIsNone(t.center_active)
        np.testing.assert_array_equal(p.patch, t.patch)


if __name__ == '__main__':
    unittest.main()
