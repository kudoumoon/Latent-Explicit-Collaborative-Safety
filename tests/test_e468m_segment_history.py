import unittest

import numpy as np

from experiments.E4_68M_relations import segment_history as s


class IntervalTest(unittest.TestCase):
    def test_missing_not_exclusion(self):
        x = np.array([[6., 6., 1.], [8., 8., 1.], [5., 5., 1.]])
        z = np.full((2, 2), 2.)
        np.testing.assert_array_equal(s.visibility(x, np.eye(3), z), [True, True, False])
        np.testing.assert_array_equal(s.visibility(x, np.eye(3), z, True), [True, False, False])
        for v in (0., .1, 1., 1.019):
            z[1, 1] = v
            self.assertFalse(s.visibility(x, np.eye(3), z).any())

    def test_shared_time_boundary(self):
        x = np.broadcast_to(np.array([[[7., 7., 1.]]]), (4, 1, 3))
        z = np.ones((49, 2, 2))
        z[36] = 2.
        parts = np.ones((3, 1, 1), bool)
        val = s.tests(x, z, np.eye(3), parts, np.ones(1))
        np.testing.assert_array_equal(val['joint'][:, 0], [False, True, True])
        self.assertFalse(val['mid'].any())

    def test_other_segments_and_unassigned_survive(self):
        p = np.zeros((3, 2, 4), bool)
        p[2, :, 0] = True
        p[0, 0, 0] = True
        h = p.any(0)
        h[:, 3] = True
        bad = np.zeros((3, 4), bool)
        bad[2, 0] = True
        y = s.retain(h, p, bad)
        np.testing.assert_array_equal(y[:, 0], [True, False])
        self.assertTrue(y[:, 3].all())

    def test_shuffle_with_matched_budget(self):
        p = np.ones((3, 2, 6), bool)
        bad = np.zeros((3, 6), bool)
        bad[:, [0, 3]] = True
        r = s.scramble(bad, p, np.arange(6))
        np.testing.assert_array_equal(r.sum(1), [2]*3)
        self.assertFalse((r & bad).any())
