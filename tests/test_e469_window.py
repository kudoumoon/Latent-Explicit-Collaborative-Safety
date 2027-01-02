import unittest
import numpy as np
from experiments.E4_69_system.window import left_edge, timely


class WindowTests(unittest.TestCase):
    def test_deadline_and_gap(self):
        self.assertTrue(timely([1, 2], [6]))
        self.assertFalse(timely([1, 3], [7]))
        self.assertFalse(timely([1, 2], [5]))

    def test_projection(self):
        k = np.array([[320., 0, 311.5], [0, 320., 179.5], [0, 0, 1]])
        self.assertEqual(left_edge([0,0,1], k, np.eye(4)), (280, 'visible'))
        self.assertEqual(left_edge([-2,0,1], k, np.eye(4)), (0, 'outside'))
        self.assertEqual(left_edge([1,0,-1], k, np.eye(4)), (560, 'behind'))
