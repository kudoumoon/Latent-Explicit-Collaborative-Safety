import unittest

import numpy as np

from experiments.E4_68K_relations.dispute import design, disputed, resolve


class Dispute(unittest.TestCase):
    def test_membership(self):
        ref = np.array([.5, .4, .4, .75, .65])
        partner = np.array([.1, .5, .6, .8, .1])
        guard = np.array([False, True, False, False, False])
        pred = np.array([.1, .1, .8, .2, .4])
        np.testing.assert_array_equal(disputed(ref, partner, guard), [1, 0, 1, 0, 1])
        p, y = resolve(ref, partner, guard, pred, False)
        np.testing.assert_array_equal(p, [.1, .4, .8, .75, .4])
        np.testing.assert_array_equal(y, [0, 1, 1, 1, 0])
        p, y = resolve(ref, partner, guard, pred, True)
        np.testing.assert_array_equal(p, [.5, .4, .8, .75, .65])
        self.assertTrue(y.all())

    def test_common_scores(self):
        extra = np.arange(11).reshape(1, 1, -1)
        scores = np.full((1, 1), .5)
        new = design(scores, scores, extra)
        np.testing.assert_array_equal(new[..., :3], design(scores, scores, None))
        np.testing.assert_array_equal(new[0, 0, 3:], [-1, 4, -1, 7])
