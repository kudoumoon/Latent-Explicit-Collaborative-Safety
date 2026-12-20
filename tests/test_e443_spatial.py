import unittest

import numpy as np

from experiments.E4_30_decode.score import measure, template
from experiments.E4_34_prefix.score import estimate
from experiments.E4_43_spatial_template.metrics import (
    EPS, FRAMES, PARTS, TERMS, ResidualBank, Template, geometry, grouped_mean,
    permutations, residual, roll_sources,
)
from experiments.E4_43_spatial_template.run import combine, worlds


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(281)
        a = self.rng.integers(0, 256, size=(17, 123, 8, 3), dtype=np.uint8)
        b = a.copy()
        changed = self.rng.random((3, 123, 8)) > .21
        changed[0, :, 3:] = False
        changed[2, 120:, :] = False
        changed[2, -1, 2] = True
        b[7:10][changed] = 255 - b[7:10][changed]
        self.refs = (a, b)
        self.mask, self.off, self.on = template(self.refs)
        self.spec = Template.build(self.mask, self.off, self.on)

    def test_pooled_denominator_matches_original_mse(self):
        video = self.rng.random(self.refs[0].shape, dtype=np.float32)
        result = self.spec.measure(video[7:10])
        legacy = measure(video, self.refs, template(self.refs), 1)
        self.assertEqual(result['N'], 3 * legacy['pixels'])
        self.assertEqual(result['terms']['p'], legacy['p'])
        t = self.on - self.off
        z = video[7:10][self.mask] - (self.off + self.on) / 2
        self.assertAlmostEqual(result['numerator']['p'], 2 * np.sum(t * z), places=10)
        for names in PARTS, FRAMES:
            self.assertAlmostEqual(sum(result['terms'][k] for k in names), legacy['p'])
        self.assertAlmostEqual(self.spec.metadata['energy'],
                               sum(self.spec.metadata['energy_by_term'].values()))
        self.assertEqual(len(self.spec.metadata['shifts']), 4)

    def test_nested_nuisance_terms_cancel(self):
        frame, _, column, band = geometry(self.mask)
        for labels, canceled in ((frame * 0, ('time', 'column', 'coarse', 'R', 'H', 'J')),
                                 (frame, ('column', 'coarse', 'R', 'H', 'J')),
                                 (column, ('coarse', 'R', 'J')),
                                 (band, ('R', 'J'))):
            baseline = np.full((*self.mask.shape, 3), .5)
            x = baseline.copy()
            x[self.mask] += self.rng.uniform(-.4, .4, size=(labels.max() + 1, 3))[labels]
            first, second = (self.spec.measure(v)['terms'] for v in (x, baseline))
            for k in canceled:
                self.assertLessEqual(abs(first[k] - second[k]), EPS, k)

    def test_shifts_preserve_support_and_break_row_or_column_aliasing(self):
        perm = permutations(self.mask)
        frame, row, column, band = geometry(self.mask)
        idx = np.arange(len(row))
        f, inv = perm['forward'], perm['inverse']
        np.testing.assert_array_equal(f[inv], idx)
        np.testing.assert_array_equal(frame[f], frame)
        self.assertGreater(np.count_nonzero(row[f] != row), 0)
        self.assertGreater(np.count_nonzero(column[f] != column), 0)
        local = perm['local_forward']
        np.testing.assert_array_equal(local[perm['local_inverse']], idx)
        np.testing.assert_array_equal(band[local], band)
        t = self.on - self.off
        np.testing.assert_allclose(grouped_mean(t, band), grouped_mean(t[local], band), atol=EPS)
        np.testing.assert_array_equal(roll_sources(np.array([1, 2, 1, 2, 1, 4]), 2, 5),
                                      [4, 3, 0, 1, 2, 5])
        for index in perm.values():
            np.testing.assert_array_equal(np.sort(index), idx)

    def test_aligned_reference_and_known_misalignment(self):
        off, on = (self.spec.measure(r[7:10] / 255)['terms'] for r in self.refs)
        for k in ('R', 'H', 'J'):
            self.assertGreater(on[k] - off[k], EPS)
        r = residual(self.mask, self.on - self.off)
        self.assertAlmostEqual(on['R'] - off['R'], 2 * np.mean(r ** 2))
        t = self.on - self.off
        perm = permutations(self.mask)
        for key in ('forward', 'inverse', 'local_forward', 'local_inverse'):
            self.assertAlmostEqual(on[key] - off[key], 2 * (t * t[perm[key]]).mean())

    def test_union_uses_target_pixels_even_outside_source_mask(self):
        mask2 = np.roll(self.mask, 3, axis=2)
        t = self.on - self.off
        specs = [(m, residual(m, t)) for m in (self.mask, mask2)]
        bank = ResidualBank(specs)
        x = self.rng.random((*self.mask.shape, 3))
        x[self.mask] = 0.
        result = bank.numerators(x)
        self.assertEqual(result[0], 0)
        self.assertNotEqual(result[1], 0)
        self.assertAlmostEqual(result[1], 2 * np.sum(x[mask2] * specs[1][1]))

    def test_factorial_matches_original_and_detects_source_swap(self):
        rows, p = [], []
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x = self.rng.random((*self.mask.shape, 3))
            value = self.spec.measure(x)
            rows.append(dict(a=a, b=b, projection=[1.25 * b - .5 * a], **value))
            p.append(value['terms']['p'])
        p = np.array(p).reshape((2, 2))
        original = dict(matrix=p.tolist(), **estimate(p))
        with self.assertRaises(ValueError):
            combine(dict(stage='model'), rows[::-1], original)
        group = combine(dict(stage='model'), rows, original)
        self.assertEqual(group['terms']['d']['p'], original['d'])
        self.assertEqual(group['projection']['d'][0], 1.25)
        self.assertEqual(group['projection']['v'][0], -.5)
        for k in TERMS:
            self.assertAlmostEqual(group['terms']['d'][k] + group['terms']['v'][k],
                                   group['terms']['natural'][k])
        for side, opposite, expected in [('left', 0, 'OL'), ('left', 1, 'RB'),
                                         ('right', 0, 'OR'), ('right', 1, 'LB')]:
            self.assertEqual(worlds(side, opposite), list(expected))

    def test_incomplete_support_and_nonfinite_input_stop(self):
        self.mask[1] = False
        with self.assertRaises(ValueError):
            Template.build(self.mask, self.off, self.on)
        with self.assertRaises(ValueError):
            self.spec.measure(np.full((*self.mask.shape, 3), np.nan))

    def test_large_rgb_support_precision(self):
        mask = np.ones((3, 480, 188), dtype=bool)
        mask[[0, 2], :, :40] = False
        mask[1, ::13, ::7] = False
        size = int(mask.sum())
        off = self.rng.integers(160, 231, (size, 3)) / 255.
        on = self.rng.integers(60, 121, (size, 3)) / 255.
        spec = Template.build(mask, off, on)
        v = self.rng.random((*mask.shape, 3), dtype=np.float32)
        result = spec.measure(v)
        self.assertAlmostEqual(sum(result['terms'][k] for k in PARTS), result['terms']['p'])
