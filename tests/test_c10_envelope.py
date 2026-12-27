import unittest

import numpy as np

from experiments.E4_67C10_evidence.envelope import attainable, compare


class TestEnvelope(unittest.TestCase):
    def test_true_may_be_below_bound(self):
        a = np.array([[1, 0], [1, 0], [0, 1], [1, 1]], bool)
        t = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], bool)
        tab, hit = attainable(a, t)
        self.assertEqual(tab, dict(with_support=3, ceiling=1, impossible=2))
        self.assertEqual(hit.tolist(), [True, False, False, False])

    def test_difference(self):
        p = np.array([1, 0, 1, 1], bool)
        q = np.array([1, 1, 0, 0], bool)
        self.assertEqual(compare(q, p, q, p, np.array([1, 1, 1, 0], bool)),
                         dict(gained=1, lost=1, changed=2))
