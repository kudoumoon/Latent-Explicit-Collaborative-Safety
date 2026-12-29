import unittest

import numpy as np
from experiments.E4_67C9_motion.capacity import Ceiling, possible, row


class ExactThresholdTests(unittest.TestCase):
    def test_ties_and_no_source(self):
        self.assertTrue(possible([row([0.], False)], 0))
        self.assertFalse(possible([row([0.], True)], 0))
        for k in range(1, 4):
            face = [1.]*k+[.625]
            self.assertFalse(possible([row(face, False), row(face, True)], k))
            self.assertTrue(possible([row(face, False), row([-v for v in face], False)], k))

    def test_small_open_interval(self):
        for k in range(1, 4):
            a = [1.]*k+[-1.]
            b = [1.]*k+[-np.nextafter(1., 2.)]
            self.assertTrue(possible([row(a, False), row(b, True)], k))
            self.assertFalse(possible([row(b, False), row(a, True)], k))

    def test_three_variable_conflict(self):
        constraints = [row(v, False) for v in np.eye(4)[:3]]
        self.assertFalse(possible(constraints+[row([1., 1., 1., 0.], True)], 3))
        self.assertTrue(possible(constraints+[row([1., 1., 1., -1e-16], True)], 3))

    def test_individually_repairable(self):
        d = np.zeros((1, 34))
        d[0, 2:4] = [1., -1.]
        labels = np.zeros(34, dtype=int)
        labels[2:4] = 1
        task = Ceiling(-np.ones(34), d, labels, np.ones(34, dtype=bool))
        self.assertEqual(task.summary()['repairable_missed'], 2)
        self.assertFalse(task.summary()['feasible'])
