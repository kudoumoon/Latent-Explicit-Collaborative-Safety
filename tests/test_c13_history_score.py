import unittest
import numpy as np
from experiments.E4_67C13_applicability.history_score import random_hits, metrics


class CoverageTest(unittest.TestCase):
    def test_uniform(self):
        counts = np.zeros((4, 12))
        counts[1, 1] = 1
        counts[2, 4:6] = 1
        counts[3, 0] = 1550
        np.testing.assert_allclose(random_hits(counts), [0., 12/1560, 1.-(1.-12/1560)**2, 1.])

    def test_balanced(self):
        v = np.array([1., 1., 0., 0.])
        result = metrics(v, v >= 0., np.array([0, 0, 1, 3]), np.array([0, 1]))
        self.assertAlmostEqual(result['macro'], .25)
        self.assertEqual(result['hits'], 2.)
