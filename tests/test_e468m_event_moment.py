import unittest
import numpy as np
from experiments.E4_68M_relations import event_moment as em


class MomentTests(unittest.TestCase):
    def test_coupling(self):
        p = np.array([0., .25, .75])
        s = np.eye(3)
        joint = em.coupled(p, s)
        np.testing.assert_allclose(joint, [[0., 0., 0.], [0., 0., .25], [0., .25, .5]])
        np.testing.assert_allclose(joint.sum(0), p)
        np.testing.assert_allclose(joint.sum(1), p)

    def test_covariance(self):
        w = np.ones((2, 1, 2))
        w[:, 0, 1] = 0.
        s = np.array([[-1.], [1.]])
        ans = em.moments(w, s.repeat(2, 1), s)
        np.testing.assert_allclose(ans[0, 0], [0., 2/3, 2/3, 0., 2/3, -2/3])
        self.assertTrue((ans[1] == 0.).all())

    def test_single_support(self):
        w = np.array([0., .5, 0.])[:, None, None]
        s = np.arange(3.)[:, None]
        ans = em.moments(w, s, s)
        np.testing.assert_allclose(ans[0, 0, -2:], 0.)

    def test_intervene(self):
        g = np.array([1, 2, 1, 2, 1, 2, 2])
        swaps, valid = em.rotate(g)
        for i in range(len(g)):
            self.assertEqual(set(swaps[valid[:, i], i]), set(np.where(g == g[i])[0])-{i})
