from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_38_reread import score as s


def toy_refs():
    off = np.zeros((17, 2, 3, 3), dtype=np.uint8)
    on = off.copy()
    on[7:10, 0, 0, 0] = 255
    on[8, 1, :, :] = 255
    return off, on


class PixelTests(unittest.TestCase):
    def test_pooled_peak_and_remaining_future_channels(self):
        refs = toy_refs()
        spec = s.template(refs)
        video = refs[1]/255.
        video[0] = 1
        video[7, 0, 0, 1] = 1  # Green counts because red differs at this pixel.
        video[8, 0, 1] = .5
        video[16, 0, 0] = 1
        row = s.score_video(video, refs, spec, 1)
        self.assertEqual(row['local_channels'], 18)
        self.assertAlmostEqual(row['local_mse'], 1/18)
        self.assertEqual(row['protected_channels'], 16*18-18)
        self.assertAlmostEqual(row['protected_mse'], (3*.25+3)/(16*18-18))
        self.assertEqual(row['first'], 1)
        self.assertAlmostEqual(row['future_mse'], (1+3*.25+3)/(16*18))
        self.assertEqual(row['direction'], 'on')
        for bit in (0, 1):
            mid = s.score_video(refs[1]/510., refs, spec, bit)
            self.assertEqual((mid['direction'], mid['error']), ('tie', .5))
        with self.assertRaisesRegex(ValueError, 'score drift'):
            s.score_video(video, refs, spec, 1, dict(row, p=2.))

    def test_direction_transitions_and_rank(self):
        rows = [dict(native_direction=a, direction=b, credit_gain=(j-i)/2,
                     unchanged_p=a == b, unchanged_rgb=False)
                for i, a in enumerate(s.DIRECTIONS) for j, b in enumerate(s.DIRECTIONS)]
        report = s.transitions(rows)
        self.assertTrue(all(v == 1 for r in report['native_to_arm'].values() for v in r.values()))
        self.assertEqual((report['repairs'], report['damage'], report['net']), (2, 2, 0))
        self.assertEqual((report['correct_to_wrong'], report['wrong_to_correct']), (1, 1))
        pair = [dict(seed=1, side='left', arm='native', world=w, n=n, bit=i, p=n*(1-i))
                for n in (0, 1) for i, w in enumerate(('O', 'L'))]
        self.assertEqual([r['rank'] for r in s.matched_pairs(pair)], [.5, 0])
        with self.assertRaises(ValueError):
            s.matched_pairs(pair[:-1])


class VideoLedgerTests(unittest.TestCase):
    def test_support_counts(self):
        cells = [(3, [0]), (4, [2, 3]), (5, [1, s.CELL])]
        self.assertEqual(s.support(cells), dict(empty=s.CELL-3, single=1, multi_same=1,
                                               multi_time=1, targets=3, multi=2))

    @patch.dict('os.environ', ROUTES_PIN='routes', CAPTURE_PIN='capture')
    def test_root_alias_coverage_prefix_and_video_hashes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'data'
            folder.mkdir()
            (folder.parent/'exit').write_text('0')
            refs = toy_refs()
            spec = s.template(refs)
            seeds = [41501]
            files, natural, ops, prior = [], {}, {}, {}

            def save(name, video):
                with (folder/name).open('xb') as f:
                    np.save(f, video, allow_pickle=False)
                return dict(file=name, file_sha256=s.digest((folder/name).read_bytes()),
                            rgb=s.digest(video), prefix='toy', past='past', dtype='float32',
                            y=s.digest(b'y'), z=s.digest(b'z'))

            def read(entries, **change):
                body = '\n'.join(map(json.dumps, entries)).encode()
                (folder/'videos.jsonl').write_bytes(body)
                seal = dict(videos=s.digest(body), routes='routes', capture='capture', part=0,
                            rows=len(entries), clips=4, generations=[s.digest(p) for p in (b'a', b'b', b'c')],
                            bytes=sum(p.stat().st_size for p in folder.glob('*.npy')))
                seal.update(change)
                events = [dict(stage='video', **r) for r in entries]+[dict(stage='end', **seal)]
                (folder/'events.jsonl').write_text('\n'.join(map(json.dumps, events)))
                raw = json.dumps(seal).encode()
                (folder/'seal.json').write_bytes(raw)
                return s.read_shard(folder, s.digest(raw), seeds, ops, natural)

            for case in s.cases(seeds):
                cells = dict(indexed=[], fixed8=[[1, [2, 3]]], fixed48=[[1, [2, 3]]])
                ops[case] = {op['arm']: op for op in s.plans(dict(cells=cells))}
                for n in (0, 1):
                    key = (*case, n)
                    off, on = [x.astype(np.float32)/255 for x in refs]
                    natural[key] = save(f'natural_{case[1]}_{n}.src', off)
                    prior[key] = s.measure(off, refs, spec, s.bits(*case[1:]))
                    for arm, plan in ops[case].items():
                        row = dict(zip(s.FIELDS, key), arm=arm, alias=plan['alias'])
                        if arm == 'fixed8':
                            name = 'video_'+'_'.join(map(str, (*key, arm)))+'.npy'
                            row.update(save(name, on))
                        files.append(row)
            videos, info = read(files[::-1])
            self.assertEqual((info['rows'], info['clips']), (32, 4))
            for change in (dict(routes='wrong'), dict(capture='wrong'), dict(part=1), dict(clips=1)):
                with self.assertRaisesRegex(ValueError, 'lineage'):
                    read(files, **change)
            with patch('experiments.E4_30_decode.score.SHAPE', refs[0].shape):
                def score():
                    return list(s.score_request(key, videos, ops[case], folder, natural, prior, refs, spec))
                scores = {r['arm']: r for r in score()}
                self.assertTrue(scores['indexed']['unchanged_rgb'])
                self.assertEqual(scores['fixed48']['credit_gain'], 1)
                self.assertEqual(scores['fixed48']['rgb'], scores['fixed8']['rgb'])
                (folder/videos[(*key, 'fixed8')][1]['file']).write_bytes(b'drift')
                with self.assertRaises(ValueError):
                    score()
            for bad in (files[:-1], files+[files[0]], [dict(r, prefix='drift') for r in files],
                        [dict(r, alias='indexed') if r['arm'] == 'uniform' else r for r in files],
                        [dict(r, alias='native') if r['arm'] == 'fixed48' else r for r in files]):
                with self.assertRaises(ValueError):
                    read(bad)
            with self.assertRaisesRegex(ValueError, 'seal'):
                s.read_shard(folder, 'bad pin', seeds, ops, natural)


def toy_panel(correct_native=False, damage_off=False, protected_drift=False):
    refs = toy_refs()
    spec = s.template(refs)
    rows, calibration = [], []
    for seed, world, side in s.cases():
        key = dict(seed=seed, world=world, side=side)
        bit = s.bits(world, side)
        original = refs[bit if correct_native else 0]/255.
        changed = refs[1 if damage_off else bit]/255.
        if protected_drift:
            changed[1] = 1
        native = s.score_video(original, refs, spec, bit)
        indexed = s.score_video(changed, refs, spec, bit)
        rt = s.score_video(refs[bit]/255., refs, spec, bit)
        calibration.append(dict(**key, arm='roundtrip', n=None, **rt))
        for n, arm in product((0, 1), s.ARMS):
            r = indexed if arm == 'indexed' else native
            rows.append(dict(**key, n=n, arm=arm, **r, alias=None, support=s.support([]),
                             native_direction=native['direction'], unchanged_p=native['p'] == r['p'],
                             unchanged_rgb=r is native, credit_gain=r['accuracy']-native['accuracy'],
                             arm_minus_indexed=r['local_mse']-indexed['local_mse']))
    return rows, calibration


class DecisionTests(unittest.TestCase):
    def test_all_seven_and_complete_panel(self):
        rows, rt = toy_panel()
        result, pairs = s.evaluate(rows, rt)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result['passed'])
        self.assertEqual((len(rows), len(rt), len(pairs)), (384, 24, 204))
        self.assertEqual(result['arms']['native']['rank'], [.5]*3)
        self.assertEqual(result['roundtrip']['rank'], [1.]*3)
        self.assertEqual(result['native_ceiling']['max_net_repairs'], 24)
        self.assertEqual(result['arms']['indexed']['on']['wrong_to_correct'], 24)
        self.assertEqual(set(result['control_minus_indexed']), set(s.CONTROLS))
        for r in result['control_minus_indexed'].values():
            self.assertEqual(len(r['leave_one_out']), 12)
            self.assertAlmostEqual(r['relative'], 1)
            self.assertGreater(min(r['leave_one_out']), 0)
        with self.assertRaises(ValueError):
            s.evaluate(rows[:-1]+[rows[1]], rt)
        with self.assertRaises(ValueError):
            s.evaluate(rows, rt[:-1])

    def test_cannot_relax_ceiling_or_trade_classes_or_damage_protected_pixels(self):
        for kwargs, gate in ((dict(correct_native=True), 'net_repairs'),
                             (dict(damage_off=True), 'false_positives'),
                             (dict(protected_drift=True), 'protected')):
            report, _ = s.evaluate(*toy_panel(**kwargs))
            self.assertFalse(report['gates'][gate])
            self.assertFalse(report['passed'])
        self.assertTrue(report['gates']['all_seven'])

    def test_layout_bootstrap_and_relative_mean_not_mean_of_ratios(self):
        draws = np.random.default_rng(438).integers(12, size=(10000, 12))
        rows = [dict(zip(s.FIELDS, (*case, n)), arm='uniform', local_mse=.125 if n else .875,
                     arm_minus_indexed=.25 if case[0] == s.SEEDS[0] else 0.)
                for case, n in product(s.cases(), (0, 1))]
        c = s.comparison(rows, 'uniform', draws)
        self.assertAlmostEqual(c['relative'], .25/12/.5)
        self.assertEqual(c['leave_one_out'][0], 0)
        self.assertAlmostEqual(c['leave_one_out'][1], .25/11)
        self.assertEqual(c['delta'][1], 0)
        self.assertTrue(c['effect_pass'])
        self.assertFalse(c['passed'])
        for r in rows:
            r['arm_minus_indexed'] = .004
        self.assertFalse(s.comparison(rows, 'uniform', draws)['effect_pass'])
        for r in rows:
            r['arm'] = 'recent'
        self.assertTrue(s.comparison(rows, 'recent', draws)['passed'])

    def test_binary_oracle_ignores_third_arm_and_chooses_per_request(self):
        rows = [dict(zip(s.FIELDS, (*case, n)), arm=arm, local_mse=loss[n])
                for case, n in product(s.cases(), (0, 1))
                for arm, loss in [('native', [.25, .75]), ('indexed', [.5, .25]), ('uniform', [0., 0.])]]
        report = s.binary_oracle(rows)
        self.assertEqual(report['best_fixed'], ['indexed'])
        self.assertEqual(report['best_fixed_mse'], .375)
        self.assertEqual(report['oracle_mse'], .25)
        self.assertAlmostEqual(report['relative'], 1/3)
        self.assertEqual((report['native_wins'], report['indexed_wins']), (24, 24))
