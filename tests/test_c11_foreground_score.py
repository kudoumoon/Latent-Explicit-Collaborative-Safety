import unittest
import numpy as np

from experiments.E4_67C11_value.foreground_score import evidence, compare


class PhysicalRead(unittest.TestCase):
    def test_joint_address(self):
        mask = np.array([True, False, True])
        hit = np.array([[0, 1, 0], [0, 1, 1]], dtype=bool)
        support = np.array([[0, 0, 0], [0, 1, 0]], dtype=bool)
        result = evidence(hit, support, mask, np.array([1, 2]))
        self.assertEqual(result.tolist(), [[True, False, False, False], [True, True, True, False]])
        rows = compare(dict(active=np.ones((1, 2), dtype=bool)), dict(all=result[None]), np.array([0]))
        self.assertEqual(rows['all']['active']['w_hit'], 1)
        self.assertEqual(rows['all']['active']['w_supported'], 0)
        self.assertEqual(rows['all']['active']['hit_without_w_hit'], 1)
