import unittest

import numpy as np

from experiments.E4_67C23_relation import contrast as f


class Contrast(unittest.TestCase):
    def test_difference_gradient(self):
        rng = np.random.default_rng(58)
        w, d = rng.normal(size=6), rng.normal(size=(20, 5))
        mass = rng.random(20)
        def obj(x):
            return f.extra(x, d, mass, 12)
        slope = obj(w)[1]
        fd = [(obj(w+t)[0]-obj(w-t)[0])/2.e-6 for t in 1.e-6*np.eye(len(w))]
        np.testing.assert_allclose(fd, slope, atol=1.e-8)
        self.assertEqual(slope[0], 0.)

    def test_source_shift_stays_in_slot(self):
        x = np.zeros((2, 144), bool)
        x[0, [11, 12]] = True
        np.testing.assert_equal(np.flatnonzero(f.shift(x, 1)), [0, 13])
        np.testing.assert_equal(f.shift(f.shift(x, 6), 6), x)
        np.testing.assert_equal(f.shift(f.shift(x, 1), -1), x)

    def test_no_substitution(self):
        h = np.ones((1, 34, 144, 4))
        p = np.ones((1, 34, 144, 12))
        m = np.ones((1, 34, 7))
        n = f.feature(m, p, h).shape[-1]
        proof = np.zeros(h.shape[:-1], bool)
        proof[0, 0, :2] = True
        report, trace = f.contrasts(np.array([[0, 1]]), proof, m, p, h, h, np.ones(n))
        self.assertEqual(report['next']['proof_donors'], 2)
        for name in f.SHIFTS:
            self.assertFalse(trace[name].any())

    def test_map_excluded_rows(self):
        length = np.repeat([0., .4, .6, .8, 1.], [1, 6, 9, 9, 9])
        act = np.zeros((2, 34, 3))
        act[..., 0] = length
        y = np.zeros((2, 34), int)
        y[:, 2] = -1
        y[:, 4] = 1
        pair, w = f.training_rows(y, act)
        self.assertEqual(len(pair), 8)
        np.testing.assert_equal(np.unique(pair[:, 0]), [4, 38])
        self.assertAlmostEqual(w.sum(), 2.)
