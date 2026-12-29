import unittest
import numpy as np

from experiments.E4_67C15_sources import competition as c


class CompetitionTest(unittest.TestCase):
    def test_winning_address_changes_owner(self):
        z = np.array([[[5., 5., 1., 3.], [1., 2., 8., 1.]]])
        rows = np.array([[0, 0, 0, 1]])
        v, owner = c.compute(z, rows, np.array([[0, 0, -1, 1]]))
        np.testing.assert_array_equal(v[0], [3.5, 3., .5, -3.])
        np.testing.assert_array_equal(owner[0], [0, 1])
        s = c.summarize(v, owner, rows[:, 0], np.array([0]), np.array([0]))
        self.assertEqual(s['restricted_max_to_all_max']['loss_owners'][0][1], 1)
        self.assertEqual(s['interaction']['net'], -1)

    def test_pooling_without_distractor(self):
        score = np.array([[[4., 4.], [1., 6.]]])
        v, _ = c.compute(score, np.array([[0, 1, 0, 1]]), np.ones((1, 2)))
        np.testing.assert_array_equal(v[0], [.5, -2., .5, -2.])
