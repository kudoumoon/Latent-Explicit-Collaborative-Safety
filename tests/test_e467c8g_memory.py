import unittest

import numpy as np

from experiments.E4_67C8G_memory import memory as m
from experiments.E4_67C8G_memory.run import shortlist, point_count


class MemoryTest(unittest.TestCase):
    def test_anchor_independent_of_query_axes(self):
        t = np.eye(4)
        t[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        change = np.eye(4)
        change[:2, :2] = [[0, -1], [1, 0]]
        change[:3, 3] = [4, 2, -3]
        np.testing.assert_allclose(m.anchor(t) @ t, m.anchor(change @ t) @ change @ t)

    def test_eviction_permanent(self):
        r = np.zeros(12, dtype=m.RECORD)
        r['id'] = np.arange(12)
        r['priority'] = [1, 2, 4, 3, 3, 6, .1, .5, .5, .1, 1, 2]
        buf = m.select(r[:0], r[:6], 'near', 2, {})
        np.testing.assert_array_equal(buf['id'], [2, 5])
        r['priority'][:6] = 999.
        final = m.select(buf, r[6:], 'near', 2, {})
        np.testing.assert_array_equal(final['id'], [2, 5])
        np.testing.assert_array_equal(final['priority'], [4, 6])
        self.assertEqual(final.nbytes, 2*m.RECORD.itemsize)

    def test_diverse_and_ties(self):
        r = np.zeros(5, dtype=m.RECORD)
        r['id'] = np.arange(5)
        r['priority'] = [3, 3, 1, 1, 0]
        r['key'][2:, 0] = [1, 1, 2]
        result = m.select(r[:0], r, 'diverse', 2, {})
        np.testing.assert_array_equal(result['id'], [0, 2])

    def test_unknown_and_fixed(self):
        self.assertEqual(shortlist(np.array([-np.inf]), 7, 10.), ([], None, None))
        pick, z, y = shortlist(np.array([-np.inf, 1., 1., 1.]), 9, -.5)
        self.assertEqual(pick, [1, 2])
        self.assertAlmostEqual(z, .5)
        self.assertAlmostEqual(z-y, np.log(3))

    def test_credits_and_constant(self):
        votes = np.zeros((34, 4))
        votes[2, :2] = [100, 1]
        votes[7, :1] = 1
        np.testing.assert_allclose(m.credits(votes)*33, [1.5, .5, 0., 0.])
        b = m.fit(np.ones((4, 3)), m.credits(votes), np.full(4, .25))
        np.testing.assert_allclose(b, [0, 0, 0, .5/33])

    def test_no_depth_and_dense_point(self):
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        depth = np.zeros((390, 32, 32))
        depth[0, 0, 0] = .50
        k = np.diag([100., 100., 1.])
        obj, x = m.batch(k, pose[None], depth, np.zeros((390, 8)), 0)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(point_count(obj[0], k, [0., 1.], pose), 1)
        self.assertEqual(obj['priority'][1], 0.)
        self.assertEqual(obj['hist'][1, -1], 1.)
        self.assertEqual(obj['hist'][0, 10], 1/1024)
