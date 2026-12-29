"""E4.40 CPU-only fixtures. No archive, confirmation layouts, or fitted images."""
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

from experiments.E4_40_codec_pose import run, score


IDS = tuple(range(-12, 0))


def reading(x, y=0., yaw=0., verified=True, fitted=True):
    raw = [x, 0., 0.]
    return dict(depth=2., candidates=[dict(initial='toy', trace=[])],
                main=dict(pose=[x, y, yaw] if fitted else None,
                          reason=None if fitted else 'no_supported_fit'),
                baseline=dict(pose=raw if verified else None, raw=raw,
                              reason=None if verified else 'check_support'))


def project(result):
    return run.public(dict(estimate=result, estimate_sha256=run.digest(run.canonical(result).encode())))


class MeasurementTests(unittest.TestCase):
    def test_native_mapping_uses_double_before_rounding_without_changing_source(self):
        frame = np.empty((480, 832, 3), dtype=np.float32)
        frame[:] = [0., .3, 1.]
        before = frame.copy()
        target = run.quantize(frame)
        self.assertEqual(target.dtype, np.uint8)
        self.assertFalse(target.flags.writeable)
        np.testing.assert_array_equal(target[0, 0], [0, 77, 255])
        np.testing.assert_array_equal(frame, before)
        for invalid in (frame.astype(float), frame[1:]):
            with self.assertRaises(ValueError):
                run.quantize(invalid)
        for x in (np.nan, np.inf, -.01, 1.01):
            frame[10, 1, 2] = x
            with self.assertRaises(ValueError):
                run.quantize(frame)

    def test_blank_keeps_all_unknowns_and_forbids_nonfinite_candidates(self):
        blank = np.full((480, 832, 3), 70, dtype=np.uint8)
        measurement = run.measure(blank, np.full((60, 80), 2.), blank)
        self.assertEqual(measurement['estimate']['candidates'], [])
        row = run.public(measurement)
        scored = score.measure_errors(row, 0., 1, 2.)
        self.assertTrue(all(scored[k]['estimate'] is None for k in score.CHANNELS))
        self.assertEqual(scored['image']['reason'], 'no_texture')
        with patch.object(run.pose, 'estimate', return_value=dict(candidates=[np.nan])):
            with self.assertRaises(ValueError):
                run.measure(blank, np.full((60, 80), 2.), blank)

    @patch.object(run, 'SEEDS', IDS)
    @patch.object(run, 'load_video')
    def test_reject_other_ledger_entries_before_reading(self, load_video):
        row = dict(seed=-1, world='L', side='left', stage='roundtrip', dtype='torch.float16',
                   file='roundtrip_-1_L_left_None.npy', n=None)
        for change in (dict(stage='natural'), dict(n=0), dict(file='natural_-1_L_left_0.npy'),
                       dict(side='right'), dict(seed=-2), dict(dtype='torch.float32')):
            with self.assertRaises(ValueError):
                run.roundtrip('toy', dict(row, **change), -1, 'L', 'left')
        load_video.assert_not_called()
        load_video.return_value = np.zeros((17, 2, 2, 3), dtype=np.float32)
        self.assertFalse(run.roundtrip('toy', row, -1, 'L', 'left').flags.writeable)
        load_video.assert_called_once_with('toy', row)

    @patch.object(run, 'SEEDS', IDS)
    def test_history_only_and_all_origins_must_match(self):
        rgb = np.zeros((13, 2, 2, 3), dtype=np.uint8)
        sensor = SimpleNamespace(valid=np.ones((60, 80), dtype=bool), meters_per_unit=1.,
                                 pose_ok=True, error_m=0., K=np.eye(3), tick=12,
                                 camera_to_world=np.eye(4), depth=np.ones((60, 80)))
        sensor.camera_to_world[2, 3] = 1.
        changed = SimpleNamespace(**dict(vars(sensor), depth=sensor.depth + .01))

        def clip(path, count, record):
            self.assertEqual(path, Path('toy/past')/f'-1_{record}.npz')
            self.assertEqual(count, 13)
            return rgb

        reader = SimpleNamespace(clip=clip, frames=lambda *_: [sensor]*13,
                                 scene=SimpleNamespace(base=SimpleNamespace(
                                     _rays=lambda w, h: (None, None, np.eye(3)))))
        past = {w: w for w in score.WORLDS}
        out = run.history(reader, Path('toy'), -1, past)
        self.assertEqual(len(out), 4)
        self.assertFalse(out['B'][1].flags.writeable)
        reader.frames = lambda seed, world: [changed if world == 'R' else sensor]*13
        with self.assertRaisesRegex(ValueError, 'unequal'):
            run.history(reader, Path('toy'), -1, past)


class ScoringTests(unittest.TestCase):
    def test_at_limit_rescaling_and_no_repair(self):
        r = score.measure_errors(project(reading(.015, yaw=.5)), 0., 1, 2.)
        self.assertFalse(r['main']['over_limit'])
        self.assertFalse(r['baseline']['over_limit'])
        self.assertAlmostEqual(r['image']['delta_px'], 3.2)
        r = score.measure_errors(project(reading(.015, y=.001)), 0., 1, 2.)
        self.assertTrue(r['main']['over_limit'])
        self.assertFalse(r['baseline']['over_limit'])
        r = score.measure_errors(project(reading(-.43, yaw=.51)), -.46, -1, 2.)
        self.assertTrue(r['main']['over_limit'])
        self.assertTrue(r['baseline']['over_limit'])
        self.assertFalse(r['image']['over_limit'])
        self.assertAlmostEqual(r['image']['estimate'], .43/.46)
        self.assertAlmostEqual(r['image']['progress_error'], -.03/.46)
        r = score.measure_errors(project(reading(-.41, verified=False, fitted=False)), -.46, -1, 2.)
        for channel in ('main', 'baseline', 'image'):
            self.assertIsNone(r[channel]['estimate'])
            self.assertIsNone(r[channel]['over_limit'])
        self.assertTrue(r['image_raw']['over_limit'])
        self.assertIsNone(r['raw']['reason'])
        with self.assertRaises(ValueError):
            score.measure_errors(project(reading(np.nan)), 0., -1, 2.)

    def test_bootstrap_has_layout_units_and_explicit_missing_pairs(self):
        draws = np.random.default_rng(440).integers(12, size=(10000, 12))
        r = score.bootstrap([1]+[0]*11, draws)
        self.assertAlmostEqual(r['mean'], 1/12)
        np.testing.assert_array_equal(r['ci95'], np.percentile((draws == 0).mean(1), [2.5, 97.5]))
        self.assertEqual(score.bootstrap([0]*12, draws)['ci95'], [0., 0.])
        missing = score.bootstrap([None]*12, draws)
        self.assertIsNone(missing['mean'])
        self.assertIsNone(missing['ci95'])
        self.assertEqual(missing['valid_draws'], 0)
        sparse = score.bootstrap([None]*11+[.12], draws)
        self.assertEqual(sparse['valid_draws'], int((draws == 11).any(1).sum()))
        self.assertEqual(sparse['layouts'], 1)
        self.assertAlmostEqual(sparse['mean'], .12)


def positions(side):
    return score.SIGNS[side]*np.r_[np.linspace(0., .46, 9), np.linspace(.46, 0., 9)[1:]]


def toy_panel():
    rows = []
    for i, (seed, world, side, tick) in enumerate(score.keys()):
        old = None
        if side is not None:
            bit = int(world in ('B', side[0].upper()))
            index = 68*IDS.index(seed) + 34*score.SIDES.index(side) + bit*17 + tick
            old = dict(index=index, target=f'ref{index}',
                       **score.measure_errors(project(reading(0.)), 0., 1, 2.))
        rows.append(dict(index=i, seed=seed, world=world, side=side, tick=tick, before=old,
                         target='repeated', fp32='also_repeated',
                         **score.measure_errors(project(reading(0.)), 0., 1, 2.)))
    return rows


@patch.object(score, 'SEEDS', IDS)
class GateTests(unittest.TestCase):
    def test_against_full_census_each_world_direction_and_channel(self):
        rows = toy_panel()
        for seed in IDS[:2]:
            start = 137*IDS.index(seed)+1
            # Interior losses affect full clips. Only one triplet is lost.
            rows[start+4].update(score.measure_errors(project(reading(0., verified=False, fitted=False)),
                                                      0., -1, 2.))
        rows[1+8].update(score.measure_errors(project(reading(0., verified=False)), 0., -1, 2.))
        report = score.summarize(rows)
        channels = report['channels']
        self.assertEqual(report['passed'], dict(main=False, image=True))
        self.assertEqual(channels['main']['by_condition']['O_left']['complete'], 10)
        self.assertEqual(channels['image']['by_condition']['O_left']['triplet'], 11)
        self.assertEqual(channels['image']['by_tick']['8']['measured'], 95)
        self.assertEqual(channels['raw']['overall']['measured'], 1644)
        self.assertEqual(channels['image']['paired']['lost'], 3)
        self.assertEqual(channels['image']['paired']['both'], 1629)
        self.assertAlmostEqual(channels['main']['intervals']['complete']['mean'], 94/96)
        self.assertEqual(report['hashes'][0]['uint8']['extra_occurrences'], 1631)
        self.assertEqual(report['original_commands'], 816)
        self.assertLess(len(json.dumps(report, allow_nan=False, indent=2)), 25_000_000)
        rows[1+137+16].update(score.measure_errors(project(reading(0., verified=False)), 0., -1, 2.))
        self.assertFalse(score.summarize(rows)['passed']['image'])
        for bad in (rows[:-1], [rows[0], *rows[2:], rows[1]], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                score.summarize(bad)

    def test_any_excess_blocks_transfer_including_nonpeak_and_still(self):
        rows = toy_panel()
        rows[4].update(score.measure_errors(project(reading(.05)), 0., -1, 2.))
        rows[137].update(score.measure_errors(project(reading(.01, yaw=.6)), 0., 1, 2.))
        report = score.summarize(rows)
        self.assertEqual(report['passed'], dict(main=False, image=False))
        main, image = [report['channels'][k] for k in ('main', 'image')]
        self.assertFalse(main['gates']['still'])
        self.assertTrue(image['gates']['still'])
        self.assertEqual(main['overall']['over_limit'], [4, 137])
        self.assertEqual(main['overall']['errors']['da']['worst_index'], 137)
        self.assertAlmostEqual(main['intervals']['any_excess']['mean'], 2/12)
        self.assertAlmostEqual(image['intervals']['any_excess']['mean'], 1/12)
        self.assertAlmostEqual(main['paired_intervals']['planar_mae_delta']['mean'], .05/1632)


class ArchiveTests(unittest.TestCase):
    def test_archived_entry_points_stop_before_reading_or_writing(self):
        with patch.object(run, 'frozen_reader') as reader, patch.object(run, 'load_capture') as load:
            for fn, args in ((run.main, ()), (run.load_sources, (None, None)),
                             (run.collect, (None,)*7)):
                with self.assertRaisesRegex(SystemExit, 'E4.40 D01 was never run'):
                    fn(*args)
            reader.assert_not_called()
            load.assert_not_called()

    def test_synthetic_pipeline_seals_before_labels_and_public_replay_needs_no_private_file(self):
        with ExitStack() as context:
            tmp = Path(context.enter_context(TemporaryDirectory()))
            root, old, panel = tmp/'data', tmp/'old', tmp/'panel'
            root.mkdir()
            old.mkdir()
            (panel/'scored').mkdir(parents=True)
            env = dict(E4_OUT=str(root), PANEL=str(panel), DECODED=str(tmp/'decoded'),
                       CAPTURE_PIN=run.CAPTURE, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            context.enter_context(patch.dict(os.environ, env))
            context.enter_context(patch.object(score, 'SEEDS', IDS))
            context.enter_context(patch.object(run, 'SEEDS', IDS))
            context.enter_context(patch.object(score, 'DATA35', old))
            context.callback(cv2.setNumThreads, cv2.getNumThreads())
            context.callback(cv2.ocl.setUseOpenCL, cv2.ocl.useOpenCL())
            rgb = np.zeros((2, 3, 3), dtype=np.uint8)
            depth = np.full((2, 2), 2.)
            records = {w: dict(rgb='prior-'+w, file_sha256='file-'+w) for w in score.WORLDS}
            audits, originals, clips = [], [], {}
            for seed in IDS:
                audits.append(dict(seed=seed, past=records, origin=run.digest(rgb),
                                   sensor=run.digest(depth)))
                for side, bit, tick in product(score.SIDES, range(2), range(17)):
                    x = float(positions(side)[tick])
                    originals.append(dict(index=len(originals), seed=seed, sign=score.SIGNS[side],
                                          group=('open', 'wall')[bit], tick=tick, pose=[x, 0., 0.],
                                          target=f'old{len(originals)}', **project(reading(x))))
                for _ in range(34):
                    originals.append(dict(index=len(originals), group='other'))
                for world, side in product(score.WORLDS, score.SIDES):
                    clips[seed, world, side, None] = dict(
                        seed=seed, world=world, side=side, n=None, stage='roundtrip',
                        dtype='torch.float16', file=f'roundtrip_{seed}_{world}_{side}_None.npy',
                        file_sha256='fake_sha', rgb='fake_rgb')
            run.write(panel/'scored', 'panel.jsonl', audits)
            run.write(old, 'inputs.jsonl', audits)
            run.write(old, 'scores.jsonl', originals)

            def hash_file(path):
                return run.digest(path.read_bytes())

            run.write(old, 'seal.json', dict(inputs=hash_file(old/'inputs.jsonl')))
            context.enter_context(patch.object(run, 'PANEL', hash_file(panel/'scored'/'panel.jsonl')))
            for which, name in [('SCORES35', 'scores.jsonl'), ('INPUTS35', 'inputs.jsonl'),
                                ('SEAL35', 'seal.json')]:
                context.enter_context(patch.object(score, which, hash_file(old/name)))

            def commands(side):
                self.assertEqual(fitter.call_count, 1644)
                seal = json.loads((root/'seal.json').read_bytes())
                self.assertEqual(seal['predictions'], hash_file(root/'predictions.jsonl'))
                self.assertEqual(seal['inputs'], hash_file(root/'inputs.jsonl'))
                return positions(side)

            def estimate(prior, sensor, current):
                self.assertIs(prior, rgb)
                self.assertIs(sensor, depth)
                self.assertEqual(current.shape, rgb.shape)
                self.assertFalse((root/'seal.json').exists())
                return reading(0.)

            reader = SimpleNamespace(file_hash=hash_file, scene=SimpleNamespace(positions=commands))
            context.enter_context(patch.object(run, 'frozen_reader', return_value=reader))
            context.enter_context(patch.object(run, 'load_capture',
                                               return_value=(clips, dict(roundtrip=run.ROUNDTRIP))))
            context.enter_context(patch.object(run, 'history',
                                               return_value={w: (rgb, depth) for w in score.WORLDS}))
            loader = context.enter_context(patch.object(
                run, 'load_video', return_value=np.zeros((17, *rgb.shape), dtype=np.float32)))
            context.enter_context(patch.object(run, 'quantize', return_value=rgb))
            fitter = context.enter_context(patch.object(run.pose, 'estimate', side_effect=estimate))
            # Only this fully synthetic fixture exercises the archived pipeline.
            with patch.object(run, 'require_release'), redirect_stdout(StringIO()):
                run.main()
            self.assertEqual(loader.call_count, 96)
            self.assertEqual(fitter.call_count, 1644)
            rows = [json.loads(line) for line in (root/'scores.jsonl').read_bytes().splitlines()]
            self.assertIsNone(rows[0]['before'])
            self.assertEqual(rows[0]['sign'], 1)
            self.assertEqual(rows[1]['before']['index'], rows[69]['before']['index'])  # O/R left
            self.assertNotEqual(rows[1]['before']['index'], rows[35]['before']['index'])  # O/L left
            self.assertEqual(rows[9]['pose'], [-.46, 0., 0.])
            self.assertEqual(rows[26]['pose'], [.46, 0., 0.])
            seal = json.loads((root/'seal.json').read_bytes())
            (root/'predictions.jsonl').rename(tmp/'private')
            result = score.replay(root)
            self.assertEqual(result['passed'], dict(main=False, image=False))
            self.assertEqual(result['channels']['main']['overall']['n'], 1644)
            self.assertEqual(result['channels']['main']['paired']['original_n'], 816)
            (root/'predictions.jsonl').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'seal mismatch'):
                run.verify_seal(root, seal, hash_file)
            (root/'scores.jsonl').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'score mismatch'):
                score.replay(root)
            (root/'inputs.jsonl').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'index seal'):
                score.replay(root)
