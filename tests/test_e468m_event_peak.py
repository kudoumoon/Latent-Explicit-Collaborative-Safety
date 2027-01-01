import unittest
import numpy as np

from experiments.E4_68M_relations import event_peak as ep


class PeakTest(unittest.TestCase):
    def test_delete(self):
        rng = np.random.default_rng(6901)
        t = rng.random((13, 15))
        v = np.ones(13, bool)
        v[3] = False
        t[~v] = 0.
        order, values, delta = ep.summarize(t, v)
        self.assertTrue((values[:, 1:] < values[:, :-1]).all())
        for j in range(4):
            u = t.copy()
            u[order[:, j], np.arange(15)] = 0.
            np.testing.assert_allclose(ep.pooled(t)-ep.pooled(u), delta[:, j], atol=1.e-12)

    def test_tied_max(self):
        t = np.ones((7, 2))
        t[:, 1] = 0.
        _, values, delta = ep.summarize(t, np.ones(7, bool))
        np.testing.assert_array_equal(delta[:, :, 1], 0.)
        self.assertTrue((delta[0, :, 0] > 0.).all())
        self.assertTrue((values[1] == 0.).all())

    def test_constrained(self):
        x = np.arange(20, dtype=float)
        features = np.stack([x, -x], axis=-1).reshape(2, 10, 2)
        y = (x > 9).reshape(2, 10)
        t, diag = ep.fit(features, y, 'both')
        self.assertLess(diag['error'], 1.e-6)
        self.assertGreater(t[1], 0.)
        self.assertEqual(t[2], 0.)
        u, _ = ep.fit(features, y, 'mass')
        np.testing.assert_allclose(u, t, atol=1.e-7)

    def test_dominance(self):
        active = np.array([[True, False, False], [False, False, False]])
        z = dict(active_block=active, ids=np.array([2, 3]), fold=np.arange(2), y=active,
                 contact=np.array([[False, False, True], [False, False, True]]),
                 base=np.zeros_like(active), pre=np.zeros_like(active))
        x = np.ones((2, 3, 2))
        x[0, 1, 0] = .1
        d = ep.dominance(z, x)
        self.assertEqual(len(d), 1)
        self.assertEqual((d[0]['free'], d[0]['contact']), (0, 1))

    def test_zero_impact(self):
        t = np.array([[.1], [.7], [.4], [.2]])
        order, peak, delta = ep.summarize(t, np.ones(4, bool))
        self.assertEqual(order[0, 0], 1)
        self.assertAlmostEqual(delta[0, 0, 1], .3)
        np.testing.assert_array_equal(delta[0, 1:, 1], 0.)
