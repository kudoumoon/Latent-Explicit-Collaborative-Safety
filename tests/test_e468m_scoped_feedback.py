import itertools
import unittest

import numpy as np

from experiments.E4_68M_relations import scoped_feedback as sf


class ScopedFeedback(unittest.TestCase):
    def test_same_source_different_arrival(self):
        # The object stays at 1 m. Only the longer action intersects it.
        now = np.array([[1., 0., 0.]]*2)
        prior = np.repeat(now[:, None], 3, 1)
        normal = np.array([[0., 0., 1.]]*2)
        action = np.array([[1., 0., 0.], [.7, 0., 0.]])
        t = np.array([[.625, .75, .875]]*2)
        gap = sf.at_clock(now, prior, action, normal, t)
        np.testing.assert_array_equal(gap < -.001, [[0, 0, 1], [0, 0, 0]])
        prior[:, :, 2] = .6
        self.assertTrue((sf.at_clock(now, prior, action, normal, t) > 0).all())

    def test_three_stamps_do_not_cover_the_interval(self):
        now = np.array([[1., 0., 0.]])
        path = np.broadcast_to(now[:, None], (1, 3, 3))
        normal = np.array([[0., 0., 1.]])
        t = np.array([[.625, .75, .875]])
        # Continuous sweep at t=1 hits the surface, the three samples never do.
        gap = sf.at_clock(now, path, np.array([[.9, 0., 0.]]), normal, t)
        flag, paid = sf.challenge(gap < -.001, np.full((1, 3), 4))
        self.assertFalse(flag.any() or paid.any())

    def test_every_reply_prefix_and_count(self):
        reply = np.array(list(itertools.product(range(5), repeat=3)))
        for m in itertools.product([False, True], repeat=3):
            use = np.broadcast_to(np.array(m), reply.shape)
            reject, paid = sf.challenge(use, reply)
            np.testing.assert_array_equal(reject, (reply[:, use[0]] == 4).all(1) & any(m))
            self.assertFalse((paid & ~use).any())
            for row, stamps in zip(reply, paid):
                ok = True
                for j in np.flatnonzero(m):
                    self.assertEqual(bool(stamps[j]), ok)
                    ok = ok and row[j] == 4
            for key in ('roll1', 'roll2', 'latest'):
                self.assertTrue((sf.masks(use)[key].sum(1) == sum(m)).all())

    def test_other_segment_survives(self):
        rows = np.array([[0, 1, 2, 7, 0, 1, -1], [0, 1, 2, 7, 0, 2, -1],
                         [0, 1, 2, 8, 1, 2, -1]])
        self.assertEqual(sf.remove_sites(rows, np.array([True, False, True])).tolist(), [8])
        rows[-1, 2] += 1
        with self.assertRaises(ValueError):
            sf.remove_sites(rows, np.ones(3, bool))

    def test_cost_sharing_and_stored_centre(self):
        q = np.array([[[[5, 27, 6, 6], [5, 27, 6, 7], [5, 27, 7, 6], [5, 27, 7, 7]]]]*2)
        x = np.array([[0, 5, 0], [0, 5, 1]])
        self.assertEqual(sf.spend(q, x, np.ones((2, 1), bool)), [2, 8, 6, 6, 3])
        self.assertEqual(sf.spend(q, x, np.zeros((2, 1), bool)), [0]*5)
