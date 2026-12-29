import unittest

import numpy as np

from experiments.E4_67C18_validity import renewal as r


class RenewalTest(unittest.TestCase):
    def test_tie_permutation(self):
        score = np.array([0, 2, 3, 2, 2])
        p, t = r.inclusion(score, 3)
        np.testing.assert_allclose(p, [0, 2/3, 1, 2/3, 2/3])
        self.assertEqual((t['tied'], t['draw']), (3, 2))
        np.testing.assert_array_equal(r.inclusion(score[::-1], 3)[0], p[::-1])

    def test_any_change_full(self):
        score = np.array([True, False, True, False])
        np.testing.assert_array_equal(r.inclusion(score, 4)[0], np.ones(4))
        np.testing.assert_array_equal(r.inclusion(score, 3)[0], [1, .5, 1, .5])

    def test_direction(self):
        old = np.array([[['PASS', 'REJECT', 'UNKNOWN']]])
        risk = np.array([[[.7, .2, .9]]])
        self.assertAlmostEqual(r.conflict(old, risk)[0], 1.5)

    def test_missing_is_not_a_fix(self):
        y = np.array([[['PENETRATION', 'FREE', 'CONTACT']]])
        old = np.array([[['PASS', 'REJECT', 'REJECT']]])
        new = np.array([[['PENETRATION', 'NONPENETRATION', 'UNKNOWN']]])
        fresh = r.certify(new, np.full(old.shape, 'UNKNOWN'))
        counts = r.counts(y, old, old, fresh, r.certify(new, old))
        self.assertEqual(fresh[0, 0, 2], 'UNKNOWN')
        self.assertEqual(counts['recovered'][0], 1)
        self.assertEqual(counts['fixes'][0], 1)

    def test_old_unknown_is_separate(self):
        old = np.full((1, 1, 1), 'UNKNOWN')
        fresh = np.full(old.shape, 'PASS')
        event = r.counts(np.full(old.shape, 'FREE'), old, old, fresh, fresh)
        self.assertEqual(event['solved'][0], 1)
        self.assertEqual(event['recovered'][0], 0)
