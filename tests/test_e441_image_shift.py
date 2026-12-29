"""E4.41A tests use synthetic pixels, ledgers and indices throughout."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from experiments.E4_41_image_shift import run, score


IDS = tuple(range(-12, 0))


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)

    def test_signed_translation_and_blind_support_without_fit(self):
        prior = np.random.default_rng(9).integers(256, size=(480, 832, 3), dtype=np.uint8)
        sensor = np.full((60, 80), 2.)
        with patch.object(run.pose, 'estimate', side_effect=AssertionError), \
                patch.object(run.pose, 'initial_poses', side_effect=AssertionError), \
                patch.object(run.pose, 'refine', side_effect=AssertionError):
            for delta in (-41, 0, 18):
                target = np.roll(prior, -delta, axis=1)
                obs = run.observe(prior, sensor, target)
                self.assertEqual(obs['delta_px'], delta)
                self.assertEqual(obs['support'], 18)
                self.assertIsNone(obs['reason'])
                score.validate_reading(obs)
                with self.assertRaises(ValueError):
                    score.validate_reading(dict(obs, support=17))
                with self.assertRaises(ValueError):
                    score.validate_reading(dict(obs, delta_px=delta+1))
            target[:96] = target[384:] = 128
            rejected = run.observe(prior, sensor, target)
            self.assertEqual(rejected['delta_px'], 18)
            self.assertEqual(rejected['reason'], 'check_support')
            score.validate_reading(rejected)
            result = score.channels(18, rejected['reason'], 100., -1, 0.)
            self.assertIsNone(result['verified']['progress'])
            self.assertIsNone(result['verified']['over_limit'])
            self.assertEqual(result['raw']['progress'], -.18)
            self.assertTrue(result['raw']['over_limit'])

    def test_no_texture_and_invalid_anchor_stay_unresolved(self):
        gray = np.full((480, 832, 3), 128, np.uint8)
        depth = np.ones((60, 80))
        obs = run.observe(gray, depth, gray)
        self.assertEqual(obs['reason'], 'no_texture')
        score.validate_reading(obs)
        for d in (0., -1., np.nan, np.inf, 1.00001):
            depth[26, 36] = d
            obs = run.observe(gray, depth, gray)
            self.assertIsNone(obs['delta_px'])
            self.assertEqual(obs['reason'], 'missing_anchor')
            score.validate_reading(obs)
        with self.assertRaises(ValueError):
            run.observe(gray, depth[1:], gray)
        with self.assertRaises(ValueError):
            run.observe(gray, depth, gray.astype(float))

    def test_fp32_mapping_and_failures(self):
        arr = np.empty((480, 832, 3), np.float32)
        arr[:] = [0., .3, 1.]
        before = arr.copy()
        img = run.quantize(arr)
        self.assertEqual(img.dtype, np.uint8)
        self.assertFalse(img.flags.writeable)
        np.testing.assert_array_equal(img[0, 0], [0, 77, 255])
        np.testing.assert_array_equal(arr, before)
        for invalid in (arr[1:], arr.astype(np.float16), arr.astype(np.float64)):
            with self.assertRaises(ValueError):
                run.quantize(invalid)
        for v in (np.inf, np.nan, 1.1, -.01):
            arr[0, 0, 1] = v
            with self.assertRaises(ValueError):
                run.quantize(arr)

    @patch.object(score, 'SEEDS', IDS)
    def test_only_the_expected_roundtrip_file_is_read(self):
        key = (-1, 'R', 'left')
        row = dict(seed=-1, world='R', side='left', n=None, stage='roundtrip',
                   dtype='torch.float16', file='roundtrip_-1_R_left_None.npy')
        with patch.object(run, 'read') as read:
            for change in (dict(stage='other'), dict(n=0), dict(seed=-2), dict(side='right'),
                           dict(dtype='torch.float32'), dict(file='../other.npy')):
                with self.assertRaises(ValueError):
                    run.roundtrip(Path('toy'), dict(row, **change), key)
            read.assert_not_called()


def toy_rows():
    rows = []
    for i, (seed, world, side, tick) in enumerate(score.keys()):
        before = None
        result = score.channels(0, None, 100., 1, 0.)
        if side is not None:
            bit = int(world in ('B', side[0].upper()))
            key = 68*IDS.index(seed) + 34*score.SIDES.index(side) + 17*bit + tick
            before = dict(index=key, target=f'ref{key}', **result)
        rows.append(dict(seed=seed, world=world, side=side, tick=tick, before=before,
                         index=i, target='repeat', fp32='repeat', **result))
    return rows


@patch.object(score, 'SEEDS', IDS)
class ScoringTests(unittest.TestCase):
    def test_boundaries_and_conditional_bootstrap(self):
        self.assertFalse(score.progress(-10, None, 100., -1, 0.)['over_limit'])
        self.assertTrue(score.progress(11, None, 100., 1, 0.)['over_limit'])
        self.assertEqual(score.progress(-40, None, 100., 1, .5)['error'], -.9)
        draws = np.random.default_rng(441).integers(12, size=(10000, 12))
        result = score.bootstrap([1]+[0]*11, draws)
        self.assertAlmostEqual(result['mean'], 1/12)
        np.testing.assert_array_equal(result['ci95'], np.percentile((draws == 0).mean(1), [2.5, 97.5]))
        sparse = score.bootstrap([None]*11+[.125], draws)
        self.assertEqual(sparse['valid_draws'], int((draws == 11).any(1).sum()))
        self.assertEqual(sparse['missing_layouts'], list(IDS[:11]))
        self.assertEqual(sparse['mean'], .125)
        empty = score.bootstrap([None]*12, draws)
        self.assertEqual(empty['valid_draws'], 0)
        self.assertIsNone(empty['ci95'])
        self.assertIsNone(empty['mean'])

    def test_joint_windows_and_no_raw_substitution(self):
        rows = toy_rows()
        reject = score.channels(30, 'check_support', 100., 1, 0.)
        rows[1].update(reject)             # First layout misses tick 0.
        rows[1+137+7].update(reject)       # Second misses tick 7.
        rows[1+2*137+4].update(reject)     # Third misses only an interior tick.
        report = score.summarize(rows)
        self.assertEqual(report['passed'], dict(primary=True, peak_window=True))
        verified = report['channels']['verified']
        self.assertEqual(report['channels']['raw']['overall']['excess'], 3)
        condition = verified['by_condition']['O_left']
        self.assertEqual([condition[k] for k in ('triplet', 'peak_window', 'five', 'complete')],
                         [11, 11, 10, 9])
        self.assertEqual(verified['by_tick']['7']['measured'], 95)
        self.assertEqual(verified['windows']['complete']['paired']['original_n'], 816)
        self.assertEqual(verified['windows']['complete']['paired']['lost'], 3)
        self.assertEqual(verified['windows']['five']['joint']['measured'], 94)
        self.assertEqual(report['hashes'][0]['uint8']['extra_occurrences'], 1631)
        self.assertEqual(report['original_commands'], 816)
        rows[1+2*137+9].update(reject)
        self.assertEqual(score.summarize(rows)['passed'], dict(primary=True, peak_window=False))
        rows[1+2*137+16].update(reject)
        result = score.summarize(rows)
        self.assertFalse(result['passed']['primary'])
        self.assertFalse(result['gates']['triplet']['O_left'])

    def test_all_accepted_frames_and_static_coverage_are_required(self):
        rows = toy_rows()
        rows[4].update(score.channels(20, None, 100., 1, 0.))
        rows[137].update(score.channels(0, 'check_support', 100., 1, 0.))
        result = score.summarize(rows)
        self.assertFalse(result['gates']['still'])
        self.assertFalse(result['gates']['no_excess'])
        self.assertFalse(result['passed']['primary'])
        verified = result['channels']['verified']
        self.assertEqual(verified['overall']['worst_index'], 4)
        self.assertEqual(verified['overall']['over_limit'], [4])
        self.assertAlmostEqual(verified['any_excess']['mean'], 1/12)
        self.assertAlmostEqual(verified['windows']['complete']['intervals']['paired_mae_delta']['mean'],
                               .2/1632)
        for bad in (rows[:-1], rows+[rows[0]], [rows[0], *rows[2:], rows[1]]):
            with self.assertRaises(ValueError):
                score.summarize(bad)


def file_hash(path):
    return run.digest(path.read_bytes())


def positions(side):
    x = np.linspace(0., .46, 9)
    return score.SIGNS[side]*np.r_[x, x[-2::-1]]


def fixture(panel, decoded, old, shape):
    """Make small but complete archives with neither other footage nor future files."""
    (panel/'past').mkdir(parents=True)
    (panel/'scored').mkdir()
    decoded.mkdir(parents=True)
    (decoded.parent/'exit').write_text('0')
    old.mkdir()
    prior = np.zeros((13, *shape), dtype=np.uint8)
    depth = np.full((60, 80), 2.)
    video = np.full((17, *shape), .3, dtype=np.float32)
    audits, ledger, original = [], [], []
    for seed in IDS:
        past = {}
        for world in score.WORLDS:
            path = panel/'past'/f'{seed}_{world}.npz'
            np.savez(path, rgb=prior)
            past[world] = dict(file_sha256=file_hash(path), rgb=run.digest(prior))
            for side in score.SIDES:
                path = decoded/f'roundtrip_{seed}_{world}_{side}_None.npy'
                np.save(path, video)
                ledger.append(dict(seed=seed, world=world, side=side, stage='roundtrip', n=None,
                                   file=path.name, file_sha256=file_hash(path), rgb=run.digest(video),
                                   dtype='torch.float16', prefix='toy-prefix', past='toy-past'))
        audits.append(dict(seed=seed, past=past, origin=run.digest(prior[12]), sensor=run.digest(depth)))
        for side, bit, tick in product(score.SIDES, (0, 1), range(17)):
            x = float(positions(side)[tick])
            value = round(x*score.F/2)*2/score.F
            simple = dict(estimate=[value, 0., 0.], reason=None)
            original.append(dict(index=len(original), seed=seed, group=('open', 'wall')[bit],
                                 tick=tick, sign=score.SIGNS[side], pose=[x, 0., 0.], target='toy',
                                 estimate_sha256='toy', baseline=simple, raw=simple))
        for _ in range(34):
            original.append(dict(group='unused', index=len(original)))
    run.write(panel/'scored', 'panel.jsonl', audits)
    run.write(decoded, 'roundtrip.jsonl', ledger)
    run.write(decoded, 'capture.json', dict(roundtrip=file_hash(decoded/'roundtrip.jsonl')))
    run.write(old, 'inputs.jsonl', audits)
    run.write(old, 'scores.jsonl', original)
    run.write(old, 'seal.json', dict(inputs=file_hash(old/'inputs.jsonl'),
                                     panel=file_hash(panel/'scored'/'panel.jsonl')))
    return depth


class ArchiveTests(unittest.TestCase):
    def test_public_replay_seal_order_and_tampering(self):
        with ExitStack() as ctx:
            tmp = Path(ctx.enter_context(TemporaryDirectory()))
            root, panel, old, decoded = tmp/'data', tmp/'panel', tmp/'old', tmp/'capture'/'data'
            root.mkdir()
            shape = (2, 3, 3)
            depth = fixture(panel, decoded, old, shape)
            ctx.enter_context(patch.object(run, 'SHAPE', shape))
            ctx.enter_context(patch.object(run, 'SEEDS', IDS))
            ctx.enter_context(patch.object(score, 'SEEDS', IDS))
            ctx.enter_context(patch.object(score, 'DATA35', old))
            ctx.enter_context(patch.object(score, 'DATA30', decoded))
            pins = dict(CAPTURE=decoded/'capture.json', ROUNDTRIP=decoded/'roundtrip.jsonl',
                        PANEL=panel/'scored'/'panel.jsonl', SCORES35=old/'scores.jsonl',
                        SEAL35=old/'seal.json', INPUTS35=old/'inputs.jsonl')
            for name, path in pins.items():
                ctx.enter_context(patch.object(score, name, file_hash(path)))
            env = dict(E4_OUT=str(root), PANEL=str(panel), DECODED=str(decoded),
                       CAPTURE_PIN=score.CAPTURE, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            ctx.enter_context(patch.dict(os.environ, env))
            ctx.callback(cv2.setNumThreads, cv2.getNumThreads())
            ctx.callback(cv2.ocl.setUseOpenCL, cv2.ocl.useOpenCL())
            sensor = SimpleNamespace(tick=12, valid=np.ones_like(depth, dtype=bool), pose_ok=True,
                                     depth=depth, K=np.eye(3), meters_per_unit=1., error_m=0.,
                                     camera_to_world=np.eye(4))
            sensor.camera_to_world[2, 3] = 1.

            def commands(side):
                self.assertEqual(observer.call_count, 1644)
                seal = json.loads((root/'seal.json').read_bytes())
                self.assertEqual(seal['inputs'], file_hash(root/'inputs.jsonl'))
                return positions(side)

            def observe(prior, d, target):
                self.assertFalse((root/'seal.json').exists())
                self.assertFalse(any(a.flags.writeable for a in (prior, d, target)))
                self.assertEqual(target[0, 0, 0], 0 if prior is target else 77)
                return dict(anchor_m=2., peaks=[[0, 1.]], delta_px=0, reason=None, support=18, mean=1.,
                            checks=[dict(r=r, c=c, reason=None, score=1., offset=[0, 0])
                                    for r, c in product((60, 420), range(112, 721, 76))])

            scene = SimpleNamespace(positions=commands, base=SimpleNamespace(
                _rays=lambda w, h: (None, None, np.eye(3))))
            reader = SimpleNamespace(scene=scene, frames=lambda *args: [sensor]*13)
            ctx.enter_context(patch.object(run, 'frozen_reader', return_value=reader))
            observer = ctx.enter_context(patch.object(run, 'observe', side_effect=observe))
            loader = ctx.enter_context(patch.object(run, 'read', wraps=run.read))
            with redirect_stdout(StringIO()):
                run.main()
            self.assertEqual(loader.call_count, 96)
            self.assertEqual(observer.call_count, 1644)
            rows = list(map(json.loads, (root/'scores.jsonl').read_bytes().splitlines()))
            self.assertIsNone(rows[0]['before'])
            self.assertEqual(rows[0]['sign'], 1)
            self.assertEqual(rows[9]['sign'], -1)
            self.assertEqual(rows[9]['expected'], 1.)
            self.assertEqual(rows[9]['before']['index'], rows[77]['before']['index'])
            self.assertNotEqual(rows[9]['before']['index'], rows[43]['before']['index'])
            self.assertEqual(rows[26]['sign'], 1)
            self.assertEqual(rows[26]['before']['verified']['delta_px'], 98)
            # Replay uses just the two ledgers and the public E4.35/E4.41 tables.
            (panel/'past').rename(tmp/'private')
            (decoded/'roundtrip_-1_O_left_None.npy').rename(tmp/'hidden.npy')
            result = score.replay(root)
            self.assertFalse(result['passed']['primary'])
            self.assertEqual(result['channels']['verified']['overall']['measured'], 1644)
            self.assertEqual(loader.call_count, 96)
            for filename, error in (('summary.json', 'summary mismatch'),
                                    ('scores.jsonl', 'score mismatch'), ('inputs.jsonl', 'index seal')):
                path = root/filename
                raw = path.read_bytes()
                path.write_bytes(raw.replace(b'"total": 1644', b'"total": 1643')
                                 if filename == 'summary.json' else b'corrupt')
                with self.assertRaisesRegex(ValueError, error):
                    score.replay(root)
                path.write_bytes(raw)
            (decoded/'roundtrip.jsonl').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'ledger changed'):
                score.replay(root)
