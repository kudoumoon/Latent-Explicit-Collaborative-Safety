import unittest

import numpy as np

from experiments.E4_67C7F_relations.feedback import (
    METHODS, choose, discounts, projected_depth, rerank)


class FeedbackTests(unittest.TestCase):
    def test_projection_uses_first_camera_depth_and_nearest_pixel(self):
        points = np.array([[31.49, 0., 2.], [31.5, 0., 2.], [-.5, 0., 2.],
                           [-.51, 0., 2.], [0., 0., 1.], [0., 0., 0.]])
        inv = np.eye(4)
        inv[2, 3] = -1.
        ids, z = projected_depth(points, inv, np.eye(3), 390)
        np.testing.assert_array_equal(ids, [0, 2])
        np.testing.assert_array_equal(z, [1., 1.])

    def test_partial_and_missing_first_depth(self):
        hist = np.zeros(82)
        hist[80], hist[81] = .75, .25
        z = np.array([1., 4.])
        result = discounts(z, hist, [4, 2, 1, 1])
        np.testing.assert_array_equal(result, [[.375, 0.], [1., 1.], [.5, .5], [0., 0.]])
        self.assertEqual(discounts(z, hist, [0, 0, 0, 0])[0].sum(), 0.)
        with self.assertRaises(ValueError):
            discounts(z, hist, [4, 3, 2, 0])

    def test_only_distinct_addresses_and_static_ties(self):
        ids = np.array([1, 8, 9])
        v = np.array([0., -2., -2.])
        self.assertEqual(choose(v, ids, 1, positive=False), 8)
        self.assertEqual(choose(v, ids, 1), -1)
        self.assertEqual(choose(v[:1], ids[:1], 1, positive=False), -1)

    def test_conditional_change_only_when_feedback_covers_candidate(self):
        cells = np.arange(3)
        cg = np.zeros((3, 82))
        cg[:, 0] = [1., .8, .4]
        cg[:, 81] = 1.-cg[:, 0]
        prior = dict(cg=cg[:, 0]/4, cover=np.ones(3), c4=np.array([3., 2., 1.]))
        xyz = np.array([[0., 0., 1.], [0., 0., 1.], [64., 0., 1.]])
        hist = np.zeros(82)
        hist[80] = 1.
        row = rerank(xyz, cells, np.zeros(3, int), np.eye(4), np.eye(3), 0, hist,
                     np.array([10, 10, 0, 0]), cg, prior, cells, 3)
        picks = dict(zip(METHODS, row['second'], strict=True))
        self.assertEqual(row['nearby'], 1)
        self.assertEqual(picks['cg_return'], 2)
        self.assertEqual(picks['cg'], 1)
        self.assertEqual(picks['cg_reverse'], 1)
        self.assertEqual(picks['cg_overlap'], 2)
        self.assertEqual(picks['geo_return'], 2)
        self.assertNotIn(row['first'], picks.values())


if __name__ == '__main__':
    unittest.main()
