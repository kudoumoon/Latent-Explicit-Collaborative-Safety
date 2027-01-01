import unittest
import numpy as np

from experiments.E4_68M_relations import event_swap as s, event_absolute as m


class AbsoluteTest(unittest.TestCase):
    def test_gradient(self):
        r = np.random.default_rng(7101)
        x, y, v = r.normal(size=(18, 13)), r.random(18) > .3, r.normal(size=13)
        p, n = r.normal(size=(2, 9, 6))
        for sep in [None, n]:
            def fun(b):
                return m.objective(b, x, y, p, sep)
            grad = [(fun(v+e)[0]-fun(v-e)[0])/2.e-5 for e in np.eye(13)*1.e-5]
            np.testing.assert_allclose(grad, fun(v)[1], atol=1.e-9)

    def test_wrong_sign(self):
        v, x, y = np.ones(2), np.zeros((2, 2)), np.zeros(2)
        def delta(dp, dn):
            p, n = np.array([[dp]]), np.array([[dn]])
            return m.objective(v, x, y, p, n)[0]
        self.assertGreater(delta(-.56, -.82), delta(-.56, 0.))
        self.assertAlmostEqual(delta(-.56, -.82), delta(-.56, .82))
        self.assertGreater(delta(-.56, -.82), delta(.56, -.82))

    def test_fixed_dose(self):
        act = np.array([[[1., 0.], [1., 1.]]])
        v = np.eye(2)
        w = v[None, :, :]
        q, z = m.alternatives(act, 0, 0, 1, v, v, 0.*v, w, np.zeros((1, 4, 2)))
        np.testing.assert_array_equal(q, act[0])
        np.testing.assert_array_equal(z, 0.)

    def test_margin(self):
        a = np.array([[[2., -.2], [.4, -.3]], [[-1., -4.], [0., -5.]], [[0., 0.], [0., 0.]]])
        np.testing.assert_allclose(m.margins(a), [1.6, -6., 0.])

    def test_full_fold(self):
        g = np.random.default_rng(7022)
        n, p, c = 39, 7, 5
        a = g.random((n, p, 34))
        x = g.normal(size=(n, p, c))
        motion = g.normal(size=(n+4, 34, 3))
        motion[1:39:3] = motion[:39:3]
        act = s.motions(motion)
        pool = [np.einsum('ipa,ipd->iad', a, v) for v in [x, -x, x]]
        raw = ((x, -x), [(a, g.random((39, 34, 8)))], [pool],
               g.random((4, 34, 8)), [v[:4] for v in pool])
        fold = np.r_[np.repeat(np.arange(13)%4, 3), np.arange(4)]
        z = dict(fold=fold, active_block=g.random((n+4, 34)) > .4, family=fold)
        swaps = np.array([[i, 0, i+1, 0] for i in range(0, n, 3)])
        masks = g.random((13, 4, p)) > .5
        prior = z.copy()
        s.fit_fold(0, {}, prior, raw, None, swaps, np.ones(13, int), masks, act, act)
        m.fit_fold(0, prior, z, raw, swaps, np.ones(13, int), masks, act, act)
        np.testing.assert_allclose(z['signed'], prior['full'])
        np.testing.assert_allclose(z['full_fixed'][:, 0], z['full_response'])
        self.assertTrue(np.isfinite(z['full']).all())
        np.testing.assert_allclose(z['static_cells'][:, :, 0], z['static_cells'][:, :, 1])
        np.testing.assert_array_equal(z['global_response'], 0.)
        np.testing.assert_array_equal(z['geometry_top'][fold[:39] == 0], -1)


    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)
        self.assertTrue(callable(m.s.es.equal_length))
