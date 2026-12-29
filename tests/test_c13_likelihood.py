import unittest
import numpy as np

from experiments.E4_67C13_applicability import likelihood as ll
from experiments.E4_67C13_applicability.physical_score import first, classify


class TestTraining(unittest.TestCase):
    def test_objective(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(5, 34, 7))
        x[:3, :, -1] = 1.
        y = rng.integers(0, 2, size=(3, 34))
        y[:, 1] = -1
        a = np.zeros((3, 34, 3))
        a[:, :, 2] = [4, 0]+[1]*9+[2]*9+[3]*9+[4]*5
        z, _, scale = ll.transform(x, y)
        self.assertTrue(np.array_equal(z[..., -1], np.zeros((5, 34))))
        self.assertEqual(scale['constant_drift'], 1)
        x[3:] *= 1.e5
        np.testing.assert_array_equal(ll.transform(x, y)[0][:3], z[:3])
        c = ll.pairs(y, a)
        t = ll.conditional._strata(y, np.array([[0, 1, 2]]))[0]
        valid = y >= 0
        for dual in (False, True):
            def fn(w):
                return ll.objective(z[:3][valid], y[valid], t, 34, c if dual else None, w)
            w = rng.normal(size=8)
            diff = [(fn(w+b)[0]-fn(w-b)[0])/2.e-6 for b in np.eye(8)*1.e-6]
            np.testing.assert_allclose(diff, fn(w)[1], rtol=0, atol=2.e-9)
            w, audit = ll.fit(z[:3], y, t, c, dual)
            self.assertLess(abs(fn(w)[1]).max(), 1.e-6)

    def test_bracket(self):
        gaps = np.array([[.1, .003, .1], [.1, .1, -.003], [.1, .1, .1]])
        first_possible, observed = first(gaps, np.array([.01]*3))
        np.testing.assert_array_equal(first_possible, [0, 1, -1])
        np.testing.assert_array_equal(observed, [-1, 2, -1])
        x = np.array([-.005, .01, -.001, .0009])
        np.testing.assert_array_equal(classify(x, x+[.001, .001, .001, .001]), [0, 1, 2, 3])
