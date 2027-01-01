import unittest

import numpy as np

from experiments.E4_68M_relations import inside_route, turn_review


class TurnReview(unittest.TestCase):
    def setUp(self):
        self.actions = np.zeros((34, 3))
        self.actions[:5, 2] = [6., 2.8, 1., 1.05, 2.]
        self.actions[5, 0] = 1.
        self.hit = np.zeros((34, 1), bool)
        self.hit[:5] = True
        self.contested = np.ones(34, bool)
        self.point = np.array([[0., 0., 1.]])
        self.delta = np.zeros((3, 1, 3))
        self.rotation = np.repeat(np.eye(3)[None], 3, axis=0)
        self.depth = np.ones((49, 30, 52))
        self.k = np.array([[120., 0., 6.], [0., 120., 6.], [0., 0., 1.]])
        self.addr = np.arange(225)[None]
        self.score = np.zeros((3, 1, 225))
        self.prior = np.ones(1)

    def review(self, **kwargs):
        return turn_review.revise(self.hit, self.point, self.delta, self.rotation, self.depth,
                                  self.k, self.actions, self.contested, self.addr, self.score,
                                  self.prior, **kwargs)

    def test_uncontested(self):
        self.contested[:] = False
        self.depth[[45, 39, 30]] = 2.
        low, uncertain, rows = self.review()
        np.testing.assert_array_equal(low, self.hit)
        self.assertFalse(uncertain.any())
        self.assertEqual(rows.shape, (0, 4))

    def test_three_intervals_share_choices_and_keep_other_support(self):
        self.depth[[45, 39, 30]] = 2.
        self.score[[0, 1, 2], 0, [1, 52, 53]] = 1.
        self.contested[3] = False
        low, uncertain, rows = self.review()
        self.assertEqual(rows.tolist(), [[0, 0, 0, 3], [1, 0, 1, 14], [4, 0, 1, 14],
                                         [2, 0, 2, 9], [4, 0, 2, 9]])
        self.assertEqual(np.flatnonzero(low).tolist(), [3])
        self.assertFalse(uncertain.any())
        self.depth[39] = 1.
        low, uncertain, rows = self.review()
        self.assertEqual(np.flatnonzero(low).tolist(), [1, 3, 4])
        self.assertFalse(uncertain.any())
        self.assertEqual(np.flatnonzero(self.hit).tolist(), [0, 1, 2, 3, 4])

    def test_last_interval_matches_existing_mirror_review(self):
        self.depth[30] = 1.1
        self.score[0, 0, 53] = 1.
        self.score[1, 0, 1] = 1.
        low, uncertain, rows = self.review()
        old = inside_route.revise(self.hit, self.point, self.delta, self.depth, self.k,
                                  self.actions, self.contested, self.addr, self.score[:2],
                                  self.prior)
        np.testing.assert_array_equal(low, old[0])
        np.testing.assert_array_equal(uncertain, old[1])
        np.testing.assert_array_equal(rows[:, [0, 1, 3]], old[2])
        self.assertEqual(rows.tolist(), [[2, 0, 2, 7], [3, 0, 2, 7], [4, 0, 2, 7]])

    def test_incomplete_endpoint_only_makes_unprotected_hits_uncertain(self):
        self.depth[30] = 2.
        for kind in ('depth', 'logit'):
            with self.subTest(kind=kind):
                self.depth[24, 0, 1] = 0. if kind == 'depth' else 1.
                if kind == 'logit':
                    self.score[0] = -np.inf
                low, uncertain, rows = self.review()
                self.assertEqual(np.flatnonzero(uncertain).tolist(), [2, 3])
                self.assertFalse((low & uncertain).any())
                np.testing.assert_array_equal(low | uncertain, self.hit)
                self.assertTrue((rows[:, 3] == -1).all())

    def test_rotate_only_future_of_raw_and_selected_chords(self):
        self.actions[2:4, 2] = .65
        self.hit[:] = False
        self.hit[2:4] = True
        self.delta[:, 0, 0] = .4
        self.rotation[:] = [[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]
        self.depth[30, :2, 4:6] = 1.1
        self.score[:, 0, 5] = 1.
        low, uncertain, rows = self.review()
        self.assertEqual(rows.tolist(), [[2, 0, 2, 5], [3, 0, 2, 5]])
        self.assertFalse(uncertain.any())
        np.testing.assert_array_equal(low, self.hit)
        self.depth[30, :2, 6] = 1.1
        self.assertFalse(self.review()[0].any())
        np.testing.assert_array_equal(self.review(ties=True)[0], self.hit)

    def test_unknown_middle_audit_does_not_authorize_support(self):
        self.depth[[24, 36]] = 1.7
        self.depth[30] = 0.
        self.contested[:] = False
        self.contested[2] = True
        audit = {}
        low, uncertain, rows = self.review(audit=audit)
        self.assertEqual(audit, dict(unknown_mid=1, unknown_no_hit=1))
        self.assertFalse(low[2, 0] or uncertain[2, 0])
        self.assertEqual(rows.tolist(), [[2, 0, 2, 0]])
