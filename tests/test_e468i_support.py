import unittest

import numpy as np
from experiments.E4_68I_convergence.support import local, restrict


class PublicSupport(unittest.TestCase):
    def test_reappearing_and_missing_are_distinct(self):
        z = np.array([[1., 2., 0.], [1., 1., 0.], [1., 2., 1.]])
        hit = np.eye(3, dtype=bool)
        flags = local(z, hit, np.ones_like(hit))
        self.assertEqual(flags['sphere'].tolist(), [True, False, False])
        self.assertEqual(flags['pair'].tolist(), [True, True, False])
        self.assertEqual(flags['plane'].tolist(), [True]*3)

    def test_no_alarm_created_outside_both_arms(self):
        old = np.array([1, 0, 0], bool)
        self.assertEqual(restrict(old, np.array([0, 1, 0], bool), np.ones(3, bool)).tolist(),
                         [True, True, False])
