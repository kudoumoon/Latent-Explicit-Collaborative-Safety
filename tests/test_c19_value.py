import unittest

import numpy as np

from wms.review_value import adjudicate, inclusion_by_group, opportunity
from experiments.E4_67C19_validity import value


class ReviewTest(unittest.TestCase):
    def test_both_directions(self):
        b = np.array(['PASS', 'REJECT', 'UNKNOWN'])
        np.testing.assert_allclose(opportunity(b, np.full(3, .8), np.full(3, .75)),
                                   [.6, .2, .8])

    def test_expired(self):
        b = np.array(['PASS', 'REJECT', 'REJECT', 'UNKNOWN'])
        new = np.array(['UNKNOWN', 'UNKNOWN', 'PASS', 'REJECT'])
        skip, read = adjudicate(b, new, np.array([False, True, False, False]))
        self.assertEqual(skip.tolist(), ['UNKNOWN', 'REJECT', 'UNKNOWN', 'UNKNOWN'])
        self.assertEqual(read.tolist(), ['UNKNOWN', 'REJECT', 'PASS', 'REJECT'])

    def test_local_quota(self):
        x = np.array([0., 5., 9., 10., 10., 10.])
        f = np.repeat([0, 1], 3)
        np.testing.assert_allclose(inclusion_by_group(x, f, 2), [0, 1, 1, 2/3, 2/3, 2/3])
        with self.assertRaises(ValueError):
            inclusion_by_group(x, f, 4)

    def test_fold_isolation(self):
        x = np.arange(18.).reshape(-1, 1)
        f = np.repeat([0, 1, 2], 6)
        y = np.tile(['UNKNOWN', 'PASS', 'REJECT'], 6)
        p = value.crossfit(x, y, f)
        y[:6] = 'PASS'
        p2 = value.crossfit(x, y, f)
        np.testing.assert_array_equal(p[:6], p2[:6])
        self.assertFalse(np.array_equal(p[6:], p2[6:]))

    def test_missing_positive_is_fatal(self):
        with self.assertRaises(ValueError):
            value.fit(np.arange(8.)[:, None], np.full(8, 'PASS'))
