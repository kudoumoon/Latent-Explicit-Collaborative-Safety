import unittest
import numpy as np

from experiments.E4_68M_relations import event_split as es


class SplitTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(6800)
        self.x = g.normal(size=(6, 8, 4))
        self.r = g.normal(size=(6, 8, 3))
        self.prior = g.random((6, 8))
        self.w = g.random((6, 8, 4, 9))*self.prior[..., None, None]
        self.labels = g.integers(4, size=(6, 8, 9))
        self.y = g.random((6, 9)) > .7
        self.valid = np.ones((6, 8), bool)

    def test_archive_names(self):
        names = [key+suffix for key in es.ALL for suffix in ('', '_gate', '_pi', '_top', '_drop', '_joint', '_mixed')]
        self.assertEqual(len(names), len(set(names)))

    def test_gradient(self):
        x, take = es.packed(self.x, self.r)
        aux = es.et.targets(x, self.w, self.prior, self.labels, self.valid, 'local')
        v = np.linspace(-.6, .9, len(take))
        for label in [None, aux]:
            def loss(t):
                return es.reduced(t, take, x, self.w, self.y, label)
            eps = 1.e-5
            g = [(loss(v+h)[0]-loss(v-h)[0])/(2*eps) for h in np.eye(len(v))*eps]
            np.testing.assert_allclose(loss(v)[1], g, atol=1.e-9)

    def test_factorization(self):
        theta = np.linspace(.2, 1.2, 18)
        _, c, _, p = es.predict(self.x, self.r, self.w, theta)
        _, g, _, q = es.predict(self.x, -self.r, self.w, theta)
        _, h, _, b = es.predict(-self.x, self.r, self.w, theta)
        np.testing.assert_array_equal(c, g)
        np.testing.assert_array_equal(p, b)
        self.assertGreater(abs(p-q).max(), .0001)
        self.assertGreater(abs(c-h).max(), .0001)

    def test_fitted_identity(self):
        theta, _ = es.fit(self.x, self.r, self.w, self.y, self.prior, self.labels, self.valid, False)
        s = es.predict(self.x, self.r, self.w, theta)[0]
        e = es.et.expit(self.x@theta[5:9])
        logits = self.r@theta[9:].reshape(3, 3)
        pi = es.et.softmax(np.concatenate([logits, np.zeros_like(e[..., None])], axis=-1), axis=-1)
        m = (self.w*pi[..., None]*e[..., None, None]).sum((1, 2))
        np.testing.assert_allclose(s, theta[0]+theta[1]*np.log1p(m), atol=1.e-10)

    def test_same_view(self):
        theta, _ = es.fit(self.x, self.x, self.w, self.y, self.prior, None, self.valid, True)
        a = es.predict(self.x, self.x, self.w, theta)
        b = es.er.model(theta, self.x, self.w, 'local')
        for i, j in zip(a, b):
            np.testing.assert_allclose(i, j, atol=1.e-10)

    def test_equal_length(self):
        a = np.array([[[1.], [1.], [1.], [1.0000009], [1.0000011]]])
        y = np.array([[False, False, True, False, False]])
        state = dict(active_block=y, fixed_block=~y & False, y=y)
        self.assertEqual(es.equal_length(state, a, {'a': y.astype(float)}), {'a': [1, 0, 1]})
