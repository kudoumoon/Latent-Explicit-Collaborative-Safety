import unittest

import numpy as np

from experiments.E4_67C23_relation import donor as h


class Donor(unittest.TestCase):
    def test_disjoint_and_slot_wrap(self):
        p = np.zeros(144, bool)
        p[12] = True
        x = np.zeros((2, 144, 4))
        _, choice = h.match(p, [12], x, x)
        self.assertEqual(choice[:5], (12, 14, 23, 13, 9))
        p[23] = True
        self.assertEqual(h.match(p, [12], x, x)[0], 'no_clean_target')
        p[12:24] = True
        p[23] = False
        self.assertEqual(h.match(p, [12], x, x)[0], 'no_control')

    def test_match_uses_both_candidates_and_channels(self):
        p = np.zeros(144, bool)
        p[0] = True
        x = np.zeros((2, 144, 4))
        y = x.copy()
        x[0, 2, 2] = y[1, 3, 0] = 1
        reason, choice = h.match(p, [0], x, y)
        self.assertEqual(reason, 'matched')
        self.assertEqual(choice[:4], (0, 4, 11, 3))
        self.assertEqual(choice[5:7], (0, 0))
        self.assertGreater(min(choice[7:]), 0)

    def test_roll_at_recipient(self):
        x = np.arange(3*2*144*4).reshape(3, 2, 144, 4)
        moved = -x-1
        idx = np.array([0, 2, 12])
        expected = x.copy()
        for i, j in enumerate(idx):
            expected[i, :, j] = moved[i, :, j]
        np.testing.assert_equal(h.intervene(x, moved, idx), expected)
        self.assertTrue((x >= 0).all())

    def test_action_weighting_and_cluster(self):
        card = h.cluster(np.array([1, 1, 1, 2]), np.array([0, 0, 0, 1]), np.array([1., 1., 1., -1.]))
        self.assertEqual(card['pair'], .5)
        self.assertEqual(card['action'], 0.)
        self.assertEqual(card['omit_range'], [-1., 1.])

    def test_matched_and_missing(self):
        trace = dict(rows=np.array([[1, 2], [3, 4], [5, 6]]), scene=np.arange(3),
                     status=np.array(['matched', 'no_clean_target', 'matched']),
                     balance=np.zeros((2, 4)), perturbation_mse=np.zeros((2, 2)))
        for k in h.HEADS:
            trace[k] = np.array([[1., 0.], [2., 0.], [-1., 0.]])
            trace[k+'__proof'] = np.array([[0., 1.], [0., 0.]])
            trace[k+'__control'] = np.array([[1., 0.], [1., 0.]])
        card = h.panel(trace, np.ones(3, bool))
        self.assertEqual(card['unmatched']['n'], 1)
        self.assertEqual(card['base']['gap']['action'], 1.5)
        self.assertEqual(card['base']['proof']['lost'], 1)
        self.assertEqual(card['base']['control']['gained'], 1)
        self.assertEqual(card['true_minus_base']['action'], 0.)
        self.assertNotIn('base', h.panel(trace, np.array([False, True, False])))
