import unittest

import numpy as np

from experiments.E4_68H5_update.protection import alerts, same_count


class Guard(unittest.TestCase):
    def test_only_old_downgrades(self):
        old = np.array([.85, .5, .4, .45])
        new = np.array([.2, .45, .5, .1])
        c = np.array([True, False, True, True])
        result = alerts(old, new, c)
        np.testing.assert_array_equal(result['protected'], [True, False, True, False])
        with self.assertRaises(ValueError):
            alerts(old, new, c.astype(float))

    def test_counts(self):
        d = np.array([[True, True, False], [True, True, False]])
        c = np.array([[True, False, False], [False, False, False]])
        rank = np.arange(6).reshape(d.shape)
        np.testing.assert_array_equal(np.flatnonzero(same_count(c, d, rank, True)), [1])
        np.testing.assert_array_equal(np.flatnonzero(same_count(c, d, rank, False)), [4])
