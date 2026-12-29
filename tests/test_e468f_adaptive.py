import unittest

import numpy as np

from experiments.E4_68F_relations.adaptive import pick


class Reallocate(unittest.TestCase):
    def test_gaps_can_redirect_without_issuing_a_decision(self):
        scores = np.array([[.3, 1., .1], [.2, .1, .8]])
        self.assertEqual(pick(scores, [0], np.array([True, True]))[0], 1)
        self.assertEqual(pick(scores, [0], np.array([False, True]))[0], 2)
        idx, gain, _ = pick(scores, [0], np.array([False, False]))
        self.assertEqual(idx, 1)
        self.assertEqual(gain, 0.)
