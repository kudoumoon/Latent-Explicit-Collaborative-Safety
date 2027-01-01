import unittest

import numpy as np

from experiments.E4_68M_relations import support_ceiling as sc


class Saturation(unittest.TestCase):
    def test_scope_partition(self):
        pre = np.array([1, 1, 0, 0, 0], bool)
        post = np.array([1, 0, 0, 0, 0], bool)
        support = np.array([0, 1, 0, 1, 1], bool)
        lo, hi = sc.bounds(pre, post, np.array([.8, .4, .49, .4, .3]), post, support)
        np.testing.assert_array_equal(lo, post)
        np.testing.assert_array_equal(hi, [1, 0, 0, 1, 1])
        actual = post.copy()
        actual[4] = True
        np.testing.assert_array_equal(sc.stages(pre, post, hi, actual)[:, 1:], np.eye(4))

    def test_no_hidden_alarm(self):
        blank = np.zeros(1, bool)
        with self.assertRaises(Exception):
            sc.bounds(blank, blank, np.array([.5]), blank, blank)

    def test_unobserved_is_not_free(self):
        self.assertEqual(sc.status(np.array([3, 2, 1])), 'unresolved')
        self.assertEqual(sc.status(np.array([1, 0, 3])), 'confirmed')
        self.assertEqual(sc.status(np.array([])), 'empty')
