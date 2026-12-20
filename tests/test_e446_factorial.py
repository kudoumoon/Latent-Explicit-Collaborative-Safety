"""E4.46 synthetic fixtures only. Keep private decodes and public scores out of tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_29_increment.run import SEEDS, bits, digest
from experiments.E4_46_factorial import algebra as alg, metrics, run, sources


def panel(left=.0625, right=.125):
    x = np.full((29, 4), .5)
    for i, (s, b) in enumerate(alg.REFERENCES):
        x[24 + i] += (2 * b - 1) * (left if s == 'left' else right) * 2
    x[16:24] = x[alg.INDEX['reference']]
    return x


def first_order(l=.0625, r=.125):
    x = panel()
    for i, cell in enumerate(alg.NATURAL):
        signs = alg.signs(cell)
        x[i] += l * signs['L'] + r * signs['R']
    return x


def nuisance():
    x = panel()
    for i, cell in enumerate(alg.NATURAL):
        s = alg.signs(cell)
        x[i] = x[16 + i // 2] + (4 * s['C'] + 2 * s['N'] + s['N'] * s['C'] + s['B']) / 64
    return x


def calculate(x):
    rgb, gram, error = alg.pixel_block(x)
    assert error.max() <= alg.EPS
    return alg.decompose(rgb, gram, x.shape[1])


class FactorialTests(unittest.TestCase):
    def test_direction_and_inverse(self):
        data = calculate(first_order())
        a = data['directions']['arms']
        expected = dict(fixed=1., current=0., natural=0., roundtrip=1., reverse=-3., swap=.6)
        for k, score in expected.items():
            self.assertAlmostEqual(a[k]['joint']['score'], score)
            self.assertEqual(a[k]['joint']['target'], .0625 ** 2 + .125 ** 2)
        self.assertEqual(data['directions']['first_order'], a['fixed']['joint'])
        self.assertEqual(data['directions']['separate_upper'], 1.)
        for arm in ('roundtrip', 'current', 'reference'):
            self.assertEqual(data['arms'][arm]['observations'], 8)
            for k, term in data['arms'][arm]['terms'].items():
                if 'N' in k:
                    self.assertEqual(term['output'], 0.)
                    self.assertIsNone(term['score'])
        self.assertEqual(data['arms']['natural']['observations'], 16)

    def test_nonnegative_oracle_uses_joint_denominator(self):
        data = calculate(first_order(-.125, .0625))['directions']
        fixed = data['arms']['fixed']
        self.assertEqual(fixed['joint']['upper'], 0.)
        self.assertEqual(fixed['left']['upper'], 0.)
        self.assertEqual(fixed['right']['upper'], 1.)
        self.assertAlmostEqual(data['separate_upper'], .8)
        zero = calculate(first_order(0., 0.))['directions']
        self.assertEqual(zero['separate_upper'], 0.)
        self.assertEqual(zero['arms']['fixed']['joint']['upper'], 0.)

    def test_nuisance_partition(self):
        data = calculate(nuisance())
        natural = data['arms']['natural']
        self.assertEqual(natural['mse'], 22 / 4096)
        c = natural['conditional']
        self.assertEqual(c['removed'], dict(C=17 / 4096, N=5 / 4096,
                                            intersection=1 / 4096, union=21 / 4096))
        self.assertEqual(c['after'], dict(C=5 / 4096, N=17 / 4096, CN=1 / 4096))
        self.assertEqual(c['d'], 12 / 22)
        self.assertEqual(data['arms']['reference']['mse'], 0.)
        rows = [dict(seed=s, **data) for s in SEEDS]
        self.assertTrue(metrics.summarize(rows)['gates']['offside_candidate'])

    def test_compare_direct_cell_averaging(self):
        x = np.random.default_rng(46).random((29, 137))
        data = calculate(x)
        for name in alg.ARMS:
            values = x[alg.INDEX[name]]
            cells = alg.CELLS[name]
            targets = np.stack([x[24 + alg.REFERENCES.index((s, bits(w, s)))] for w, s, _ in cells])
            direct = ((values - targets) ** 2).mean(1)
            details = data['arms'][name]
            np.testing.assert_allclose(details['clip_mse'], direct, rtol=0, atol=alg.EPS)
            self.assertAlmostEqual(details['mse'], direct.mean(), places=12)
            for drop in ('C', 'N', 'CN'):
                keep = [k for k in 'ABCN' if k not in drop]
                keys = [tuple(alg.signs(cell)[k] for k in keep) for cell in cells]
                pred = np.stack([values[[k == key for k in keys]].mean(0) for key in keys])
                self.assertAlmostEqual(details['conditional']['after'][drop],
                                       ((pred - targets) ** 2).mean(), places=12)

    def test_unequal_denominators_and_41510(self):
        values = [.1] * 12
        values[SEEDS.index(41510)] = -1.
        draws = np.random.default_rng(446).integers(12, size=(10000, 12))
        stats = metrics.interval(values, draws)
        self.assertAlmostEqual(stats['without_41510'], .1)
        self.assertEqual(stats['minima'], [41510])
        self.assertLess(stats['ci'][0], 0.)
        data = calculate(first_order())
        rows = [dict(seed=s, **data) for s in SEEDS]
        rows[0] = dict(seed=SEEDS[0], **calculate(nuisance()))
        report = metrics.summarize(rows)
        self.assertAlmostEqual(report['stats']['d']['mean'], (12 / 22 + 11 * .5) / 12)
        self.assertTrue(report['gates']['fixed_candidate'])
        self.assertTrue(report['gates']['offside_candidate'])
        with self.assertRaises(ValueError):
            metrics.summarize(rows[:-1] + [rows[0]])

    def test_zero_target_and_zero_natural_mse(self):
        data = calculate(panel(0., 0.))
        self.assertIsNone(data['directions']['separate_upper'])
        self.assertIsNone(data['arms']['natural']['conditional']['d'])
        stats = metrics.summarize([dict(seed=s, **data) for s in SEEDS])
        self.assertEqual(stats['stats']['fixed']['undefined'], list(SEEDS))
        for gate in ('calibrated', 'fixed_candidate', 'offside_candidate', 'close_coefficient_family'):
            self.assertFalse(stats['gates'][gate])

    def test_precision_and_closure(self):
        rng = np.random.default_rng(123)
        a = rng.random((24, 11, 3), dtype=np.float32)
        b = rng.integers(0, 256, (5, 11, 3), dtype=np.uint8)
        with patch.object(run, 'BLOCK', 7):
            raw, gram, _ = run.frame_moments([*a, *b])
        x = np.concatenate([a.astype(float), b.astype(float) / 255]).reshape(29, -1)
        np.testing.assert_allclose(raw, x @ x.T, rtol=0, atol=alg.EPS)
        alg.validate_grams(raw, gram, x.shape[1])
        gram[3, 5] += .1
        with self.assertRaises(ValueError):
            alg.validate_grams(raw, gram, x.shape[1])
        with self.assertRaises(ValueError):
            run.frame_moments([*a, *b.astype(float)])
        with self.assertRaises(ValueError):
            alg.pixel_block(x.astype(np.float32))
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            alg.pixel_block(x)

    def test_trace_breaks(self):
        q = dict(seed=41501, world='O', side='left', n=0, code=[36, 36, 27, 27],
                 view_x=[.091796875, .18359375, .091796875, 0.], noise_seed=41501, noise=0,
                 input=0, native=0, hashes=dict(output=0), dtype='torch.bfloat16')
        trace = [dict(i=i, t=t, input=i, velocity=i, before=i, after=i + 1,
                      velocity_dtype='torch.bfloat16') for i, t in enumerate(sources.TIMES)]
        saved = {k: dict(native=j, dtype='torch.bfloat16') for k, j in [('first', 1), ('final', 4)]}
        event = dict(trace=trace, saved=saved)
        link = dict(world='L', source='O', b=0, end=4, natural_b='z')
        clip = dict(z='z')
        sources.trace_check(q, event, link, clip)
        for record, key in ((trace[1], 'before'), (trace[3], 't'), (q, 'code'), (q, 'noise'),
                            (link, 'end'), (link, 'natural_b'), (link, 'world')):
            old, record[key] = record[key], None
            with self.assertRaises(ValueError):
                sources.trace_check(q, event, link, clip)
            record[key] = old

    def test_public_replay_and_score_drift(self):
        rgb, gram, error = alg.pixel_block(first_order())
        factor = alg.CHANNELS / 4
        cases, previous = {}, {a: dict(layouts=[]) for a in alg.ARMS}
        previous_frames = {}
        for name in alg.ARMS:
            x = alg.raw_errors(rgb, 4, name)
            previous_frames[name] = np.repeat(x[:, None], 16, axis=1).tolist()
            for s in SEEDS:
                previous[name]['layouts'].append(dict(seed=s, future_mse=x.mean()))
                for cell, mse in zip(alg.CELLS[name], x, strict=True):
                    cases[(name, s, *cell)] = dict(future_mse=mse, per_frame=[0.] + [mse] * 16)
        with TemporaryDirectory() as tmp, patch.object(sources, 'public',
                                                       return_value=(cases, previous, {}, {})):
            root = Path(tmp)
            rows = []
            for s in SEEDS:
                record = dict(seed=s, channels=alg.CHANNELS, frames=list(range(1, 17)),
                              max_inverse_error=error.tolist(), frame_mse=previous_frames,
                              rgb_gram=(rgb * factor).tolist(), coefficient_gram=(gram * factor).tolist())
                rows.append(metrics.score_layout(record, cases, previous))
                run.save(root, 'grams.jsonl', record)
                run.save(root, 'layouts.jsonl', rows[-1])
            files = {p.name: digest(p.read_bytes()) for p in root.iterdir()}
            run.save(root, 'summary.json', dict(sources=sources.PINS, files=files, epsilon=alg.EPS,
                                                rgb_order=alg.RAW_ORDER, coefficient_order=alg.COEF_ORDER,
                                                statistics=metrics.summarize(rows)))
            self.assertTrue(metrics.verify(root)['fixed_candidate'])
            record['frame_mse']['current'][0][3] += .001
            with self.assertRaises(ValueError):
                metrics.score_layout(record, cases, previous)
            run.save(root, 'grams.jsonl', record)
            with self.assertRaises(ValueError):
                metrics.verify(root)


if __name__ == '__main__':
    unittest.main()
