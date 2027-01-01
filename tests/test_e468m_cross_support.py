import unittest

import numpy as np

from experiments.E4_68M_relations import cross_support as cs


class CrossSupport(unittest.TestCase):
    def test_subset_labels(self):
        hit = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0],
                        [0, 0, 1], [1, 1, 0], [0, 0, 0]], bool)
        labels = np.array([[0, 1, 3], [0, 0, 3], [1, 1, 3], [1, 2, 3],
                           [2, 1, 3], [1, 2, 3], [1, 1, 3]])
        i, j, same, matched, counts = cs.subsets(hit, labels)
        self.assertEqual(counts, (5, 1, 2))
        np.testing.assert_array_equal(i, [1, 1])
        np.testing.assert_array_equal(j, [2, 3])
        np.testing.assert_array_equal(same, [False, True])
        self.assertTrue(matched.all())

    def test_matching_and_ties(self):
        hit = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], bool)
        labels = np.array([[0, 1, 1], [0, 1, 0], [1, 1, 1]])
        _, _, pred = cs.donor(hit, labels, np.array([[.8, .1, .1], [1/3]*3]),
                             np.array([.1, .2, .05]), np.random.default_rng(0))
        np.testing.assert_array_equal(pred[0, :3], [1., .5, 0.])
        self.assertTrue((pred[1, 3:] == .5).all())
        self.assertEqual(pred[1, 2], 1.)

    def test_point_order(self):
        obs = np.ones((1, 3, 1), bool)
        depth = np.array([[[.5], [.6], [.8]]])
        y = np.array([[[1], [0], [2]]])
        report = cs.same_point(obs, y, 2*depth-5, depth, np.array([0]))
        self.assertEqual(report['macro'], [1., 1.])
        self.assertEqual(report['comparisons'], 1)
        self.assertEqual(report['different'], 0)

    def test_empty_no_result(self):
        self.assertIsNone(cs.population([], None)['macro'])
