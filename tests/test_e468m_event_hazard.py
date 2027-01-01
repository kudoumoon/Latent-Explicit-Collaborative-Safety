import unittest
import numpy as np
from experiments.E4_68M_relations import event_hazard as eh


class HazardTest(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(6501)
        self.w = gen.random((3, 12, 4, 7))
        self.x = gen.normal(size=(3, 12, 5))
        self.y = gen.random((3, 7)) < .25
        self.t = gen.normal(size=10)

    def test_gradient(self):
        def fn(t):
            return eh.objective(t, self.x, self.w, self.y)
        eps = 1.e-5
        numerical = [(fn(self.t+v)[0]-fn(self.t-v)[0])/(2*eps)
                     for v in eps*np.eye(len(self.t))]
        np.testing.assert_allclose(numerical, fn(self.t)[1], atol=1.e-9)

    def test_leave_one_out_all_paths(self):
        h, g, _, r = eh.predict(self.t, self.x, self.w)
        delta, before = eh.drops(self.w[1], g[1], r)
        np.testing.assert_allclose(before, h[1])
        for p in range(len(g[1])):
            w = self.w.copy()
            w[1, p] = 0.
            new = eh.predict(self.t, self.x, w)[0]
            np.testing.assert_allclose(h[1]-new[1], delta[p], atol=1.e-12)
            self.assertTrue((new <= h).all())

    def test_all_inputs_missing(self):
        h, _, _, r = eh.predict(self.t, self.x, self.w*0.)
        np.testing.assert_allclose(h, r[0])
        self.assertTrue(np.isfinite(eh.objective(self.t, self.x, self.w*0., self.y)[0]))

    def test_fold_frontend(self):
        index = np.array([(i, k) for i in range(5) for k in range(4)])
        fold = np.arange(5) % 4
        rows = np.array([0, 1, 4])
        for f in range(4):
            a = eh.selection(index, rows, fold, f, True)
            np.testing.assert_array_equal(index[a, 1], f)
            b = eh.selection(index, rows, fold, f, False)
            np.testing.assert_array_equal(index[b, 1], fold[rows])

    def test_fit(self):
        coef, stat = eh.fit(self.x, self.w, self.y)
        self.assertTrue(stat[1] < 1.e-5)
        self.assertEqual(coef.size, 10)
