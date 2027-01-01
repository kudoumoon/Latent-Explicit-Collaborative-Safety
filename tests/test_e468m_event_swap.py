import unittest
import numpy as np

from experiments.E4_68M_relations import event_swap as s


class SwapTest(unittest.TestCase):
    def test_balance(self):
        w = np.array([[[[1., 2.], [0., 1.]], [[0., 0.], [4., 5.]]]])
        z = s.balance(w)
        np.testing.assert_allclose(z.sum(-1), [[[1., 1.], [0., 0.]]])
        np.testing.assert_allclose(z[0, 0, 0], [1/3, 2/3])

    def test_pseudo(self):
        action = np.tile(np.eye(3)[[0, 0, 0, 1, 2]], (3, 1, 1))
        out = s.motions(action, True)
        np.testing.assert_array_equal(out[:, :2, 1:], action[:, :2])
        self.assertTrue((out[:, 2:, 1:] != action[:, 2:]).any(-1).all())
        np.testing.assert_array_equal(out[0], out[1])

    def test_objective(self):
        g = np.random.default_rng(7004)
        v = g.normal(size=14)
        x, y = g.normal(size=(30, 14)), g.random(30) > .4
        r = g.normal(size=(14, 5))
        for d in [r, None]:
            def loss(theta):
                return s.objective(theta, x, y, d)
            grad = [(loss(v+u)[0]-loss(v-u)[0])/2.e-5 for u in np.eye(14)*1.e-5]
            np.testing.assert_allclose(grad, loss(v)[1], atol=1.e-9)

    def test_swap_involution(self):
        native = np.array([[[1.], [2.], [3.]], [[2.], [3.], [6.]]])
        w = np.array([[[[1., 0., 0.], [0., 1., 0.]], [[.5, 0., 0.], [0., 0., .5]]]])
        d = s.direct(native, [0], [1], w)
        np.testing.assert_allclose(d[..., 0], [[-1.5, -2.5]])
        np.testing.assert_allclose(s.direct(native, [1], [0], w), -d)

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
        s.fit_fold(0, {}, z, raw, None, swaps, np.ones(13, int), masks, act, act)
        self.assertTrue(np.isfinite(z['full']).all())
        np.testing.assert_allclose(z['static_cells'][:, :, 0], z['static_cells'][:, :, 1])
        np.testing.assert_array_equal(z['global_response'], 0.)
        np.testing.assert_array_equal(z['geometry_top'][fold[:39] == 0], -1)
