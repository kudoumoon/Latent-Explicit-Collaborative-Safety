import unittest

import numpy as np
from experiments.E4_67C4A_audit.run import quartet, sources


class ArchiveChecks(unittest.TestCase):
    def test_unique_points_same_block(self):
        s = sources(*map(np.array, ([2], [3], [1], [2])))
        self.assertTrue(s['own_pixel'] and s['common_pixel'])
        self.assertFalse(s['own_block'])

    def test_exclusive_and_competing(self):
        s = sources(*map(np.array, ([1, 2, 0], [1, 0, 3], [0, 2, 0], [0, 0, 3])))
        self.assertTrue(s['own_block'] and s['common_block'])
        with self.assertRaises(ValueError):
            sources(*map(np.array, ([2], [3], [0], [0])))

    def test_absence_is_not_free(self):
        labels = np.array([['FREE', 'FREE'], ['BLOCK', 'FREE']])
        count = np.zeros((2, 2, 3))
        change = np.array([True, False, False])
        a = quartet(0, 1, labels, count, change)
        self.assertTrue(a['eligible'])
        self.assertFalse(a['supported'])
        count[1, 0, 0] = 2
        self.assertTrue(quartet(0, 1, labels, count, change)['localized'])
        count[0, 1, 0] = 1
        self.assertFalse(quartet(0, 1, labels, count, change)['localized'])
        labels[0, 1] = 'CONTACT'
        self.assertFalse(quartet(0, 1, labels, count, change)['eligible'])
