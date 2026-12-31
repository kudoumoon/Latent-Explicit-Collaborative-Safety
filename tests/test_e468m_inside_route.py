import unittest
import torch
import numpy as np
from experiments.E4_68M_relations import inside_route as m


class Within(unittest.TestCase):
    def test_slots(self):
        d = [torch.arange(5), torch.arange(5)+10]
        self.assertEqual(m.replace(d, 0, 1, 'old').tolist(), [0, 11, 12, 3, 4])
        self.assertEqual(m.replace(d, 0, 1, 'current').tolist(), [0, 1, 2, 3, 14])
        self.assertEqual(m.replace(d, 0, 1, 'both').tolist(), [0, 11, 12, 3, 14])
        self.assertEqual(d[0].tolist(), list(range(5)))

    def test_directions(self):
        rows = list(m.exchanges(range(4)))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(set(rows)), 40)
        self.assertEqual(sum(i == d for i, d, _ in rows), 4)

    def test_no_review_keeps_alarms(self):
        h = np.array([[True, False]])
        lo, u, r = m.revise(h, None, None, None, None, None, np.array([False]), None, None, None)
        self.assertTrue(np.array_equal(lo, h))
        self.assertFalse(u.any())
        self.assertFalse(len(r))
