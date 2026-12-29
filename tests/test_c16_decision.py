import unittest
import numpy as np

from experiments.E4_67C16_value import observations as o, decision as d


class TestQueries(unittest.TestCase):
    def test_tile(self):
        k = np.array([[10., 0., 15.], [0., 10., 15.], [0., 0., 1.]])
        xyz = np.array([[.1, 0., 1.], [-2., 0., 1.], [0., 0., 0.], [1., 1., 1.]])
        self.assertEqual(o.project(k, xyz, np.array([True, True, True, False])).tolist(),
                         [53, -1, -1, -1])

    def test_duplicates_not_charged(self):
        a = np.array([[[1, 1, -1, 2], [0, 0, -1, -1]]])
        b = d.dedup(a)
        self.assertEqual(b.tolist(), [[[1, -1, -1, 2], [0, -1, -1, -1]]])
        h = d.grant(b, np.array([[0, 1, 1], [1, 0, 1]], bool))
        self.assertEqual(h.tolist(), [[[True, False, False, True], [True, False, False, False]]])

    def test_contact_clip_and_stop(self):
        k = np.array([[10., 0., 15.], [0., 10., 15.], [0., 0., 1.]])
        depth = np.zeros((20, 20), dtype=np.float32)
        depth[15, 15] = .05
        a = np.array([[0., 0., .5], [0., 0., 0.], [0., 0., -.5]])
        self.assertFalse(o.sweep(k, depth, a).any())
        depth[15, 15] = .7
        self.assertFalse(o.sweep(k, depth, a).any())
        depth[15, 15] = .698
        self.assertEqual(o.sweep(k, depth, a).sum(1).tolist(), [1, 0, 0])

    def test_blind_budget(self):
        x = np.array([[3., 2., 1., 1., 6.]])
        c = np.array([[False, True, True, True, False]])
        self.assertEqual(d.triage(x, c).tolist(), [[3, 0, 1, 2, 4]])
        self.assertEqual(d.braided(x, x).tolist(), [[4, 0, 1, 2]])
        self.assertEqual(d.braided(x, -x).tolist(), [[4, 2, 0, 3]])

    def test_no_independent_veto(self):
        v = np.array([True, False, False, False])
        q = np.array([False, True, True, False])
        m = np.array([False, False, True, True])
        self.assertEqual(d.decide(v, q, m).tolist(), [True, False, True, False])

    def test_address_layout(self):
        v = np.arange(2*3*5).reshape(2, 3, 1, 5)
        b = np.array([1, 0, 0])
        p = np.broadcast_to(np.array([4, 1, 0, 3]), (3, 3, 2, 4))
        np.testing.assert_array_equal(d.pick(v, b, p)[1, 1, 0], [9, 6, 5, 8])
