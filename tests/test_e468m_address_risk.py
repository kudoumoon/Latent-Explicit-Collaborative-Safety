import unittest
import numpy as np

from experiments.E4_68M_relations import event_witness as m


class WitnessTest(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def setUp(self):
        rng = np.random.default_rng(7501)
        self.x = rng.normal(size=(3, 4, 3))
        self.g = np.concatenate([np.ones((3, 2, 1)), rng.normal(size=(3, 2, 2))], -1)
        self.q = rng.normal(size=(3, 2, 4, 2))
        self.area = np.full((3, 4), .25)
        self.y = np.eye(3, 2, dtype=bool)
        self.p = np.zeros((3, 2, 4), dtype=bool)
        self.p[0, 0, :2] = True
        self.theta = rng.normal(size=10)

    def loss(self, mode, theta, repeat=False):
        idx = [0, 0, 1, 2, 3] if repeat else [0, 1, 2, 3]
        area = self.area[:, idx]
        if repeat:
            area[:, :2] *= .5
        r, u = m.target(self.y, self.p[..., idx], area)
        args = (self.x[:, idx], self.g, np.log(area), self.q[:, :, idx])
        loss, grad = m.objective(theta, *args, self.y, r, u, mode)
        score, addr, _, lognorm = m.compute(theta, *args)
        pr = np.exp(addr-lognorm[..., None])
        return loss, grad, score, pr, r

    def test_gradient(self):
        for arm in ('event', 'split', 'joint'):
            x = self.theta
            eps = np.eye(len(x))*1.e-6
            numerical = [(self.loss(arm, x+t)[0]-self.loss(arm, x-t)[0])/2.e-6 for t in eps]
            np.testing.assert_allclose(self.loss(arm, x)[1], numerical, atol=2.e-8, rtol=0.)

    def test_mass_conservation(self):
        for arm in ('event', 'split', 'joint'):
            a, b, c, d, target = self.loss(arm, self.theta)
            e, f, g, h, other = self.loss(arm, self.theta, True)
            np.testing.assert_allclose(b, f, atol=1.e-12)
            np.testing.assert_allclose(c, g)
            np.testing.assert_allclose(d[..., 0], h[..., :2].sum(-1))
            np.testing.assert_allclose(d[..., 1:], h[..., 2:])
            self.assertAlmostEqual(e-a, 0. if arm == 'event' else np.log(2.)*.5/self.y.size)

    def test_missing(self):
        r, u = m.target(self.y, self.p, self.area)
        self.assertEqual(u.sum(), 1)
        self.assertTrue(u[1, 1])
        self.assertAlmostEqual(r.sum(), 1.)
        for mode in ['joint', 'split', 'event']:
            coef, diag = m.fit(self.x, self.g, self.area, self.q, self.y, self.p, mode)
            self.assertLess(diag[1], 1.e-6)
