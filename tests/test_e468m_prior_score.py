import unittest
import numpy as np
from experiments.E4_68M_relations import prior_score as ps


class Bound(unittest.TestCase):
    def test_all_sources_not_any(self):
        h = np.array([[[[1, 0, 0], [1, 1, 0]]]], bool)
        far = np.array([[[0, 1]]], bool)
        r = ps.partition(h, far)
        self.assertEqual(r['history'].tolist(), [[True, True, False]])
        self.assertEqual(r['all_pass'].tolist(), [[False, True, False]])
        self.assertEqual(r['remaining'].tolist(), [[True, False, False]])

    def test_offset(self):
        z = np.arange(1560).reshape(1, 30, 52)
        q = ps.surrounding(z)
        self.assertEqual(q[0, 0].tolist(), [0, 1, 52, 53])
        self.assertEqual(q[0, -1].tolist(), [1506, 1507, 1558, 1559])
