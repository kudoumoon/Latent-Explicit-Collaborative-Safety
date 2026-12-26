"""Synthetic coverage of scene splitting, trajectory corrections and raw replay."""
import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.design import predict
from experiments.E4_67C9_motion.residual import (
    scene_folds, source_fit, source_predict, train_offset,
)


class MotionResidual(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(112)
        self.y = np.tile([1, 0, -1, 0], (8, 1))
        self.b = rng.normal(size=(11, 4))
        counts = (0, 1, 2, 1, 1, 3, 0, 2, 2, 1, 0)
        self.d = [rng.normal(size=(k, 4)) for k in counts]
        self.x = [rng.normal(size=(k, 41)) for k in counts]

    def test_scenes_and_full_replay(self):
        rng = np.random.default_rng(21)
        geo = {k: rng.normal(size=(19, 5, 3))
               for k in ('actions', 'last', 'local', 'recent', 'wrong')}
        geo['global'] = rng.uniform(size=(19, 200))
        geo.update(velocity=geo['actions'][..., 0], accel=geo['actions'][..., 1])
        y = np.tile([1, 0, 0, 1, -1], (16, 1))
        names = [f'unit_{i%8}' for i in range(16)]
        folds = scene_folds(names)
        np.testing.assert_array_equal(folds[:8], folds[8:])
        offset = train_offset(geo, y, names)
        ref = {k: values for k, values, _ in predict(geo, y, 'A', {})}
        np.testing.assert_array_equal(offset[16:], ref['local']['local'])
        changes = np.flatnonzero(folds == folds[1])
        y[changes, :4] = 1-y[changes, :4]
        other = train_offset(geo, y, names)
        np.testing.assert_array_equal(offset[changes], other[changes])
        self.assertFalse(np.allclose(offset[16:], other[16:]))

    def test_wide_train_basis_full_gradient_and_ignored_candidates(self):
        result = source_fit(self.b, self.y, self.d, self.x)
        raw = np.vstack(self.x[:8])
        center = raw.mean(axis=0)
        rms = np.sqrt(np.mean(np.sum((raw-center)**2, axis=1)))
        beta = np.r_[result.w[0]+center @ result.w[1:], rms*result.w[1:]]
        derivative = beta.copy()
        for y, offset, d, x in zip(self.y, self.b, self.d, self.x):
            a = d.T @ np.column_stack((np.ones(len(x)), (x-center)/rms))
            eligible = y >= 0
            err = expit(offset + a @ beta)-y
            derivative += a[eligible].T @ err[eligible]
        np.testing.assert_allclose(derivative, 0., atol=1e-6)
        changed = [a.copy() for a in self.d]
        for a in changed:
            a[:, 2] += 9
        again = source_fit(self.b, self.y, changed, self.x)
        np.testing.assert_array_equal(result.w, again.w)

    def test_missing_and_substitution(self):
        scores, w, coeff, usable = source_fit(self.b, self.y, self.d, self.x)
        self.assertEqual(scores.shape, (3, 4))
        self.assertEqual(w.shape, (42,))
        np.testing.assert_array_equal(usable, [bool(len(d)) for d in self.d])
        np.testing.assert_array_equal(scores[-1], self.b[-1])
        self.assertEqual(len(coeff[-1]), 0)
        np.testing.assert_allclose(scores[0], self.b[8]+self.d[8].T @ coeff[8])
        # Swapping descriptions while holding D fixed is a genuine intervention.
        swapped = [f[::-1] for f in self.x[8:]]
        held = source_predict(self.b[8:], self.d[8:], swapped, w, n_train=0)
        np.testing.assert_allclose(held.coeff[0], coeff[8][::-1])
        self.assertFalse(np.allclose(held.scores[0], scores[0]))
        # Renaming sources consistently cannot change the answer.
        both = source_predict(self.b[8:], [d[::-1] for d in self.d[8:]], swapped, w, n_train=0)
        np.testing.assert_allclose(both.scores, scores, atol=1e-12)
        changed = self.x[:8]+[f+1000 for f in self.x[8:]]
        np.testing.assert_array_equal(source_fit(self.b, self.y, self.d, changed).w, w)

    def test_constant_only_and_zero_difference(self):
        features = [np.empty((len(a), 0)) for a in self.d]
        self.d[8][:, 3] = 0.
        scores, w, coeff, _ = source_fit(self.b, self.y, self.d, features)
        self.assertEqual(w.shape, (1,))
        np.testing.assert_allclose(coeff[8], w[0])
        self.assertEqual(scores[0, 3], self.b[8, 3])
        np.testing.assert_allclose(scores[0], self.b[8]+self.d[8].sum(axis=0)*w[0])

    def test_invalid_inputs_are_visible(self):
        with self.assertRaisesRegex(ValueError, 'training tracks'):
            source_fit(self.b, self.y, [v[:0] for v in self.d], [z[:0] for z in self.x])
        with self.assertRaisesRegex(ValueError, 'source block'):
            source_fit(self.b, self.y, self.d, [np.ones_like(z) for z in self.x])
        with self.assertRaisesRegex(ValueError, 'source contrast'):
            source_fit(self.b, self.y, [v*0 for v in self.d], self.x)
        with self.assertRaisesRegex(ValueError, 'source features'):
            source_fit(self.b, self.y, self.d, [self.x[1], *self.x[1:]])
        with self.assertRaisesRegex(ValueError, 'training scenes'):
            scene_folds(['a', 'b', 'c', 'd'])
        self.d[1][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'candidate differences'):
            source_fit(self.b, self.y, self.d, self.x)
