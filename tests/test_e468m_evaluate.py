import unittest
import numpy as np
from experiments.E4_68M_relations.evaluate import profile, contrast


class Score(unittest.TestCase):
    def test_transfers(self):
        states = np.array([0, 0, 1, 2, 3])
        contact = np.array([False, True, False, False, False])
        new = np.array([False, True, True, False, True])
        old = ~new
        self.assertEqual(profile(states, contact, new),
                         dict(miss=1, free=0, contact=1, by_state=[0, 1, 0]))
        self.assertEqual(contrast(states, contact, new, old)['danger'], dict(saved=2, lost=1))
