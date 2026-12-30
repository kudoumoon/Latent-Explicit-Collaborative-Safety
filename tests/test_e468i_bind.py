import unittest

import numpy as np

from experiments.E4_68H5_update.motion import describe
from experiments.E4_68I_convergence import bind


class Binding(unittest.TestCase):
    def test_peaks_mean_and_tied_contributions(self):
        votes = np.zeros((1, 2, 2, 3))
        votes[0, 0, 0] = [1., 1., .5]
        beta = np.array([2., 3., 0., 0., 0., 0., 0., 0.])
        x, change = bind.allocate(votes, beta)
        np.testing.assert_allclose(change[0, 0], [2., 2., .5])
        np.testing.assert_allclose(x @ beta, change.sum(bind.AXES))
        with self.assertRaises(ValueError):
            bind.allocate(votes, beta[:7])

    def test_frozen_features_and_missing(self):
        z = np.array([[1.6, .5, .4, .3], [1.5, .6, 0., .4], [1.4, .7, .5, 0.]])
        rays = np.array([[1., 0.], [.9, .2], [.8, .4], [.7, -.4]])
        a = np.array([[1., 0.], [-1., 0.], [0., 0.]])
        b, c, x, med = bind.sources(z, rays, a, np.arange(8.))
        np.testing.assert_array_equal(x, describe(z, rays, a)[0])
        self.assertFalse(c[..., 2:].any())
        self.assertFalse(med[..., 2:].any())
        self.assertTrue(np.isneginf(b[..., 3]).all())
        np.testing.assert_allclose(b.max(bind.AXES), (.199 - bind.r.swept_distance(
            z[-1, :3, None]*rays[:3], a).min(1))/.20)

    def test_competitor_floor_and_positive_invariance(self):
        b = np.array([[[.5, .4], [-2., -3.]]])
        c = np.array([[[-1., 0.], [0., 0.]]])
        bound, guard = bind.interventions(b, c)
        np.testing.assert_allclose([bound, guard], [[-.1], [-.1]])
        wrong = bind.shifted(c, np.ones(2, bool))
        np.testing.assert_array_equal(bind.interventions(b, wrong), [[0.], [0.]])
        np.testing.assert_array_equal(bind.interventions(b, c[:, ::-1]), [[0.], [0.]])
        c[0, 1, 1] = 2.
        np.testing.assert_array_equal(bind.interventions(b, c)[1], [1.])
        b[0, 1, 1] = -np.inf
        with self.assertRaises(ValueError):
            bind.interventions(b, c)

    def test_zero_motion_and_probability(self):
        a = np.eye(2)
        b, c, _, med = bind.sources(np.ones((3, 2)), a, a, np.arange(8.))
        p = np.array([.17, .88])
        for offset in (*bind.interventions(b, c), *bind.interventions(b, med)):
            np.testing.assert_array_equal(p, bind.transfer(p, offset))
        with self.assertRaises(ValueError):
            bind.transfer(np.ones(2), np.zeros(2))

    def test_fold_leakage(self):
        fits = [dict(name='free', fold=f, coefficients=[0.]*8,
                     train=[i for i in range(13) if i % 4 != f],
                     test=[i for i in range(13) if i % 4 == f]) for f in range(4)]
        fits.extend([dict(name='full')]*12)
        self.assertEqual(len(bind.coefficients(fits)), 4)
        fits[1]['train'].append(1)
        with self.assertRaises(ValueError):
            bind.coefficients(fits)
