import unittest

import numpy as np

from experiments.E4_68M_relations import reply_plan as rp, reply_acquire as ra


class ReplyPlan(unittest.TestCase):
    def test_real_clock(self):
        for i, dt in enumerate(([1, 3, 5], [1, 3, 5], [3, 6, 9])):
            a, b = rp.sh.ENDPOINT[i:i+2]
            p, q = np.zeros(3), np.ones(3)*(a-b)
            np.testing.assert_allclose(rp.line(p, q, i)[:, 0], dt)

    def test_four_neighbors_and_clock_control(self):
        obs = dict(k=np.eye(3)[None])
        rows = np.array([[0, 0, 1, 2, 0, 0, -1]])
        p = np.array([[[6., 18., 1.], [6.3, 18., 1.], [6.9, 18., 1.]]])
        q = rp.addresses(rows, p, obs)
        self.assertTrue(np.array_equal(q[0, ..., 2:], q[1, ..., 2:]))
        self.assertEqual(q[0, 0, :, 0, 1].tolist(), [47, 45, 43])
        self.assertEqual(q[1, 0, :, 0, 1].tolist(), [43, 45, 47])
        self.assertEqual(ra.split(q[0])[2].sum(), 9)
        self.assertEqual(ra.split(q[2])[1].sum(), 12)

    def test_unseen_and_behind(self):
        for p in ([624., 18., 1.], [6., 18., 0.], [1., 1., -1.]):
            self.assertIsNone(rp.corners(np.array(p), np.eye(3), 1))

    def test_frozen_scope(self):
        ok = rp.select(np.array([.6, .4, .9, .1]), np.array([.2, .3, .2, .0]),
                       np.array([.8, .5, .99, .499]), np.array([0, 0, 1, 0], bool))
        self.assertEqual(ok.tolist(), [True, True, False, False])
