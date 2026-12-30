import unittest

import numpy as np

from experiments.E4_68H5_update.fit import learn, transfer
from experiments.E4_68H5_update.motion import describe, design, solve


class Direction(unittest.TestCase):
    def test_motion_support(self):
        motion = np.array([[1., 0.], [-1., 0.]])
        ray = np.array([[1., 0.]])
        z = np.array([[1.6], [1.5], [1.4]])
        change, source = describe(z, ray, motion)
        self.assertGreater(change[0, 4], .8)
        self.assertEqual(source[0, 1, 0], 0)
        self.assertFalse(change[1, :4].any())
        # Even the receding action has a positive Gaussian tail in half two.
        expected = np.exp(-.5*(1.7/.2)**2) - np.exp(-.5*(1.9/.2)**2)
        np.testing.assert_allclose(change[1, 4], expected, atol=0, rtol=1.e-12)
        for seq in ((1.4, 1.4, 1.4), (1.6, 0., 1.4), (1.5, 1.3, 1.4)):
            values, peak = describe(np.array(seq)[:, None], ray, motion)
            self.assertFalse(values.any())
            self.assertTrue((peak == -1).all())

    def test_time_symmetry(self):
        # This statistic cannot tell which of the two motions came first.
        a = np.array([[1., 0.]])
        s = [describe(np.array([[1.75], [mid], [1.375]]), a, a)[0]
             for mid in (1.5, 1.625)]
        np.testing.assert_array_equal(*s)

    def test_solver(self):
        x = np.array([3., 1., -1.]).reshape(3, 1, 1)
        b = np.zeros((3, 1))
        y = np.array([[True], [False], [False]])
        a, _, t = design(x, b, y, True)
        np.testing.assert_array_equal(t, [1, 0, 0, 1, .5, 0])
        np.testing.assert_array_equal(a.ravel(), [3, 1, -1, 2, 2, -4])
        beta, trace = solve(x, b, y)
        self.assertGreater(beta[0], 0)
        self.assertLess(trace[-1][1], 1.e-8)
        np.testing.assert_array_equal(solve(x*0, b, y)[0], [0.])
        p = np.array([.13, .5, .95])
        np.testing.assert_array_equal(transfer(p, np.zeros(3)), p)
        self.assertLess(transfer(p, -np.ones(3))[1], .5)

    def test_fold_isolation(self):
        rng = np.random.default_rng(267)
        bank = {k: rng.random((39, 3, 8)) for k in ('center', 'measured')}
        y = rng.random((39, 3)) > .6
        offset = rng.normal(size=y.shape)
        bits = rng.random((39, 3, 10))
        first, _ = learn(bank, offset, bits, y)
        test = np.arange(39)//3 % 4 == 2
        y[test] = ~y[test]
        second, _ = learn(bank, offset, bits, y)
        for name in first:
            np.testing.assert_array_equal(first[name][test], second[name][test])
