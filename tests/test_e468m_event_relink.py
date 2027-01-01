import unittest
import numpy as np
from experiments.E4_68M_relations import event_relink as er


class RelinkTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(6601)
        self.x = g.normal(size=(4, 10, 3))
        self.w = g.random((4, 10, 4, 8))
        self.y = g.random((4, 8)) > .6

    def test_gradients(self):
        for mode, n, old in [('sum', 5, np.full(self.x.shape[:2], .3)), ('sum', 8, None),
                             ('shared', 11, None), ('local', 17, None)]:
            t = np.linspace(.2, 1.1, n)
            def obj(a):
                return er.objective(a, self.x, self.w, self.y, mode, old)
            eps = 1.e-5
            grad = [(obj(t+v)[0]-obj(t-v)[0])/(2*eps) for v in np.eye(n)*eps]
            np.testing.assert_allclose(obj(t)[1], grad, atol=1.e-9)

    def test_smooth(self):
        for mode, n in [('sum', 8), ('shared', 11), ('local', 17)]:
            t = np.linspace(-1., 1., n)
            def obj(a):
                return er.smooth(a, self.x, self.w, self.y, mode)
            eps = 1.e-5
            grad = [(obj(t+v)[0]-obj(t-v)[0])/(2*eps) for v in np.eye(n)*eps]
            np.testing.assert_allclose(obj(t)[1], grad, atol=1.e-9)

    def test_removal(self):
        for mode in ('sum', 'shared', 'local'):
            t, _ = er.fit(self.x, self.w, self.y, mode)
            s, c, _, pi = er.model(t, self.x, self.w, mode)
            delta, value = er.drops(self.w[0], c[0], t, pi[0] if pi is not None else None)
            np.testing.assert_allclose(value, s[0], atol=1.e-10)
            w = self.w.copy()
            w[0, 4] = 0.
            new = er.model(t, self.x, w, mode)[0]
            np.testing.assert_allclose(delta[4], s[0]-new[0], atol=1.e-10)
            self.assertTrue((delta >= 0).all())

    def test_identical_experts(self):
        w = np.repeat(self.w[:, :, :1], 4, 2)
        shared = er.model(np.ones(11), self.x, w, 'shared')
        local = er.model(np.ones(17), self.x, w, 'local')
        np.testing.assert_allclose(shared[0], local[0])
        self.assertFalse(np.allclose(shared[3], local[3]))

    def test_frozen_constant(self):
        gate = np.full(self.x.shape[:2], .5)
        t, _ = er.fit(self.x, self.w, self.y, 'sum', gate)
        self.assertEqual(len(t), 5)
        np.testing.assert_allclose(er.model(t, self.x, self.w, 'sum', gate)[1], gate)
