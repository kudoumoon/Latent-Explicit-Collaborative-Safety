import unittest

import numpy as np

from experiments.E4_68M_relations import surface_track as s


class TestTransport(unittest.TestCase):
    def test_hinge_coordinate_change_and_normal_sign(self):
        for angle in (.8, -.72, .0000000001):
            for pivot in (np.array([2., -4.]), np.array([-3., -.2])):
                c, q = np.cos(angle), np.sin(angle)
                turn = np.array([[c, q], [-q, c]])
                n = np.array([.6, -.8])
                line = np.r_[n, n@pivot]
                old = np.r_[n@turn, n@turn@pivot]
                for sign in (1, -1):
                    r, shift = s.transport(line, old*sign)
                    np.testing.assert_allclose(r, turn, atol=1.e-14)
                    np.testing.assert_allclose(pivot@r+shift, pivot, atol=1.e-14)
                    x = np.c_[np.array([pivot+[.8, .6], pivot-[.8, .6]]), [0., .5]]
                    path = s.predict(x, [old, old, old, line], np.eye(3)[:, :2])
                    np.testing.assert_allclose(path[:, 1, :2], (x[:, :2]-pivot)@turn.T+pivot)
                    np.testing.assert_array_equal(path[:, 1, 2], x[:, 2])

    def test_translation_limit(self):
        line = np.array([0., 1., 2.])
        earlier = line + [0., 0., 1.]
        r, d = s.transport(line, -earlier)
        np.testing.assert_equal(r, np.eye(2))
        np.testing.assert_equal(d, [0., 1.])

    def test_consensus_and_degeneracy(self):
        p = np.array([[1., float(i)] for i in range(4)] +
                     [[float(i), 6.] for i in range(4, 7)])
        self.assertIsNone(s.fit_line(np.repeat(p[:1], 4, 0), np.ones(4)))
        a = s.fit_line(p, np.ones(len(p)))
        b = s.fit_line(p, np.array([1., 1., 1., 1., 10., 10., 10.]))
        np.testing.assert_allclose(abs(a), [1., 0., 1.])
        np.testing.assert_allclose(abs(b), [0., 1., 6.])

    def test_missing_and_motion(self):
        z = np.ones((25, 8))
        rays = np.c_[np.linspace(-.3, .3, 8), np.zeros(8), np.ones(8)]
        action = np.array([[.75, 0., 0.], [0., 0., .75], [0., 0., 0.]])
        def test():
            return s.solve(z, rays, action, {a: np.ones(8)/8 for a in s.ARMS})
        self.assertEqual(test()[1]['hy'], 'no_change')
        z[:2] = 0.
        self.assertEqual(test()[1]['hy'], 'incomplete')
        z[:] = np.linspace(1.3, 1., 25)[:, None]
        d, state = test()
        self.assertEqual(state['hy'], 'tracked')
        self.assertTrue(d['hy__hit'][1].any())
        self.assertFalse(d['hy__hit'][[0, 2]].any())
        self.assertFalse(d['static__hit'].any())
        z[0] = 0.
        d, state = test()
        self.assertEqual(state['hy'], 'unresolved')
        self.assertFalse(d['hy__available'])
        self.assertTrue(d['recent__available'])
