import unittest
import numpy as np

from experiments.E4_68M_relations import event_approach as m


class ApproachTest(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def test_signed(self):
        p = np.array([[0., 0., 0.], [0., 0., 1.]])
        a = np.array([[1., 0., 0.], [-1., 0., 0.]])
        v = np.ones(2, bool)
        q = np.ones((2, 3, 2))
        u = m.offsets(p, np.diag([1., 1., 0.]), a)
        w = {k:m.weights(q, v, u, k) for k in m.ARMS[1:]}
        np.testing.assert_array_equal(w['signed'][0, 3:], -w['signed'][1, 3:])
        np.testing.assert_array_equal(w['absolute'][0], w['absolute'][1])
        np.testing.assert_allclose(w['signed'][:, 3:], (w['action']+w['point'])[:, 3:])
        self.assertGreater(np.abs(w['signed'][1, 3:]).sum(), 0.)

    def test_exchange(self):
        rng = np.random.default_rng(74)
        v = np.array([True, True, False, True])
        w = rng.normal(size=(5, 3, 4))*v
        theta = rng.normal(size=(6, 3))
        x, y = rng.normal(size=(2, 4, 6))
        d = m.decompose(w, v, x-y, theta)
        def read(a):
            return np.einsum('ati,it->a', w, (a-a[v].mean(0))@theta)
        for r in (np.zeros_like(v), v, np.arange(4) == 1):
            after = np.where(r[:, None], y, x)
            np.testing.assert_allclose(read(x)-read(after), d[1][:, r].sum(1), atol=1.e-12)
        np.testing.assert_allclose(d[:, :, ~v], 0.)

    def test_fit(self):
        rng = np.random.default_rng(74)
        n, k = 8, 7
        z = dict(fold=np.arange(n)%4, family=np.arange(n), active_block=rng.random((n, 34)) < .3,
                 roll=np.full((n, 34), np.nan))
        q = rng.random((n, 34, 3, k))
        v = rng.random((n, k)) > .12
        q *= v[:, None, None]
        off = [m.offsets(rng.normal(size=(k, 3)), np.eye(3), rng.normal(size=(34, 3))) for _ in v]
        f = m.train(z, rng.normal(size=(n, 34, 5)), q, off, v, rng.normal(size=(n, k, 7)),
                    rng.normal(size=(n, k, 15)))
        self.assertEqual(len(f), 9)
        self.assertTrue(np.isfinite(z['roll']).all())
