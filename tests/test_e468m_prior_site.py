import unittest

import numpy as np

from experiments.E4_68M_relations import prior_site as ps


class PriorSite(unittest.TestCase):
    def test_queries(self):
        q = ps.addresses()
        self.assertEqual(q.shape, (1479, 11, 3))
        self.assertEqual(len(np.unique(q.reshape(-1, 3), axis=0)), 1479*11)
        self.assertFalse(((q[..., 1:] % 12 == 6).all(-1)).any())
        np.testing.assert_array_equal(q[:, 6, 1:], ps.grid())

    def test_no_cancellation(self):
        r = np.full((5, 9), 1.0)
        r[1, 5] = 1.4
        r[2, 4] = 0.
        r[3] = .98
        r[4] = 1.02
        z = np.array([[.5, 2], [1, 1], [.5, 1], [0, 1], [1, 1.]])
        self.assertEqual(ps.relation(z, r).tolist(), [[2, 3], [4, 4], [0, 0], [0, 1], [1, 1]])
        with self.assertRaises(ValueError):
            ps.relation(z, r*np.nan)

    def test_signed_action(self):
        a = np.array([[0., 0., 1.], [0., 0., -1.], [.5, 0., 0.], [0., 0., 0.]])
        d, u = ps.geometry(np.array([[0, 0]]), np.array([[.5, .8]]), np.eye(3), a)
        np.testing.assert_allclose(d[0, 0], [0, .5, .5, .5], atol=1.e-8)
        np.testing.assert_allclose(u[0, :, 0], [.5, .8])
        self.assertTrue((u[0, :, 3] == 0).all())
