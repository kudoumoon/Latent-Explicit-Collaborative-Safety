import unittest

import numpy as np

from experiments.E4_67C2_local.run import cross, ridge
from experiments.E4_67C7F_relations.cg import (
    METHODS, channels, coarse, combine, df, fit_kernel, match_df, paired)


class CgAttribution(unittest.TestCase):
    def test_same_ridge_and_train_only_scale(self):
        rng = np.random.default_rng(9123)
        x = rng.normal(size=(12, 5))
        y = rng.dirichlet(np.ones(4), 8)
        w = np.r_[np.full(8, 1/8), np.zeros(4)]
        ids = np.array([2, 4, 5])
        k, diag = channels(x, w, ids)
        self.assertAlmostEqual(w @ diag, 1.)
        np.testing.assert_allclose(k, cross(x, w, ids))
        prob, info = fit_kernel(k, ids, w, y)
        np.testing.assert_allclose(prob, ridge(k, ids, w, y), atol=1e-10)
        x[8:] *= 17
        alt = channels(x, w, ids)[0]
        np.testing.assert_allclose(alt[:8], k[:8])
        self.assertAlmostEqual(fit_kernel(alt, ids, w, y)[1]['df'], info['df'])

    def test_match_df_uses_training_spectrum(self):
        spectrum = np.array([4., .2, .06, .0])
        lam = match_df(spectrum, 2.1)
        self.assertAlmostEqual(df(spectrum, lam), 2.1)
        with self.assertRaises(ValueError):
            match_df(spectrum, 3.5)

    def test_symmetric_controls(self):
        rng = np.random.default_rng(312)
        factors = {k: rng.normal(size=(8, 4)) for k in 'CGH'}
        factors['shifted_G'] = np.roll(factors['G'], 1, axis=0)
        k = {name: z @ z.T for name, z in factors.items()}
        for method in METHODS:
            a = combine(method, k, .53)
            np.testing.assert_allclose(a, a.T)
            self.assertGreater(np.linalg.eigvalsh(a).min(), -1e-10)
        wrong = combine('C_add_G_wrong', k, .53)
        np.testing.assert_allclose(3*wrong-k['C']*k['shifted_G'], k['C']+k['G'])
        self.assertFalse(np.allclose(wrong, combine('CG', k, .53)))

    def test_coarse_is_only_a_change_of_resolution(self):
        p = np.zeros((2, 82))
        p[0, [0, 9, 79, 81]] = [.3, .2, .1, .4]
        p[1, 80] = 1.
        v = coarse(p)
        np.testing.assert_allclose(v[:, 80:], p[:, 80:])
        np.testing.assert_allclose(v[0, :10], .05)
        np.testing.assert_allclose(v[0, 70:80], .01)
        np.testing.assert_allclose(v.sum(1), 1.)
        np.testing.assert_allclose(coarse(v), v)

    def test_loo_groups_not_candidates(self):
        v = paired([3, 4, 4, 4], [1, 0, 0, 0])
        self.assertEqual(v['macro'], .5)
        self.assertEqual(v['leave'], [0., 1.])
        self.assertIsNone(paired([3], [1.])['leave'])
