import unittest
import numpy as np

from experiments.E4_67C22_segment.cross import counts


class Cross(unittest.TestCase):
    def test_interaction(self):
        x = np.full((2, 2, 108, 2, 3), 'UNKNOWN')
        x[1, 1, 0, 1, 0] = 'PASS'
        x[1, 1, 20, 1, 0] = 'PASS'
        x[1, 0, 20, 1, 0] = 'PASS'
        report = counts(x)
        self.assertEqual(report['interaction'], 1)
        self.assertEqual(report['verify_on_memory'], [1, 0])
        self.assertEqual(report['plan_on_memory'], [2, 0])
        self.assertEqual(report['layouts'], 2)
