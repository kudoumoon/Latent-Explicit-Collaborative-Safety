import unittest
import numpy as np

from experiments.E4_68M_relations import event_teach as et


class TeachTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(6700)
        self.x = g.normal(size=(4, 9, 3))
        self.q = g.random((4, 9, 4, 8))
        self.prior = g.random((4, 9))
        self.w = self.prior[..., None, None]*self.q
        self.labels = g.integers(4, size=(4, 9, 8))
        self.valid = np.ones((4, 9), bool)
        self.y = g.random((4, 8)) < .2

    def test_conditional(self):
        np.testing.assert_allclose(et.conditional(self.w, self.prior), self.q)
        self.prior[0, 1] = 0.
        with self.assertRaises(Exception):
            et.conditional(self.w, self.prior)

    def test_shuffle(self):
        for key, axis in [('actions', 2), ('sites', 1)]:
            t, stats = et.shuffle(self.labels, key, 1)
            np.testing.assert_array_equal((self.labels == 0).sum(axis), (t == 0).sum(axis))
            np.testing.assert_array_equal(self.labels >= 2, t >= 2)
            self.assertGreater(sum(row[1] for row in stats), 0)

    def test_gradient(self):
        for mode, n in [('shared', 11), ('local', 17)]:
            aux = et.targets(self.x, self.w, self.prior, self.labels, self.valid, mode)
            def obj(z):
                return et.objective(z, self.x, self.w, self.y, mode, aux)
            v = np.linspace(-1., 1., n)
            eps = 1.e-5
            g = [(obj(v+b)[0]-obj(v-b)[0])/(2*eps) for b in eps*np.eye(n)]
            np.testing.assert_allclose(obj(v)[1], g, atol=1.e-9)
            np.testing.assert_array_equal(obj(v)[1][:8], et.er.smooth(v, self.x, self.w, self.y, mode)[1][:8])

    def test_weight(self):
        _, _, weights, y = et.targets(self.x, self.w, self.prior, self.labels, self.valid, 'local')
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertAlmostEqual(weights[y].sum(), .5)
        self.assertTrue((weights[self.labels[(self.labels < 2).any(-1)] >= 2] == 0.).all())

    def test_edits(self):
        pi = et.softmax(self.q[..., 0], axis=-1)
        self.valid[:, 2:4] = False
        for k in ('roll', 'flat'):
            p = et.edit(pi, self.valid, k)
            np.testing.assert_allclose(p.sum(1), pi.sum(1))
            np.testing.assert_array_equal(p[~self.valid], pi[~self.valid])
            self.assertFalse(np.array_equal(pi, p))

    def test_replay(self):
        t, _ = et.fit(self.x, self.w, self.y, 'local', None)
        u, _ = et.er.fit(self.x, self.w, self.y, 'local')
        np.testing.assert_array_equal(t, u)
