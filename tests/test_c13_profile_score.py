import unittest
import numpy as np

from experiments.E4_67C13_applicability.profile_score import flip, report


class ScoreTest(unittest.TestCase):
    def test_contrast(self):
        plus = np.array([[0], [1], [1], [3], [1], [1]])
        minus = np.array([[1], [0], [1], [0], [1], [1]])
        direction = flip(plus, minus)
        self.assertEqual(list(direction[:, 0]), [1, -1, 0, 0, 0, 0])
        results = report(direction*.5, direction, np.arange(6)[:, None],
                         np.arange(6).reshape(-1, 3), np.arange(2),
                         plus == minus, dict(main=np.ones_like(plus, bool)))
        self.assertEqual(results['opposite']['plus'], 1)
        self.assertEqual(results['flip_vs_stable']['plus'], 2)
        self.assertEqual(results['balanced_accuracy'], 1.)
