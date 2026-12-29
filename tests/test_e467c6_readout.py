import unittest

import numpy as np

from experiments.E4_67C6_readout.bind import optical
from experiments.E4_67C6_readout.metrics import comparison, impact, matching, rank


class TestReadout(unittest.TestCase):
    def test_frame(self):
        frame = np.array([[0, 0, 1, 2], [1, 0, 0, 3], [0, 1, 0, 4], [0, 0, 0, 1]])
        np.testing.assert_allclose(optical([[1, 0], [0, 0]], frame), [[0, 0, 1], [0, 0, 0]])

    def test_group(self):
        self.assertEqual(rank(0, 0), .5)
        u = comparison({0: [1, 1], 1: [0]}, {0: [0, 0], 1: [1]})
        self.assertEqual(u['leave'], [-1., 1.])
        self.assertEqual(u['macro'], .5)
        self.assertAlmostEqual(u['micro'], 2/3)

    def test_intervention(self):
        s = np.log([3., 1., 1.])
        target = np.array([True, False, False])
        cov = np.array([2, 8, 2])
        v = impact(.1, s, np.zeros(3), target, cov)
        self.assertAlmostEqual(v['mass'], .6)
        self.assertAlmostEqual(v['all_support'], np.log(5/3))
        self.assertEqual(v['top_lost'], 1)
        self.assertEqual(v['control'], 0)
        self.assertEqual(v['coverage_gap'], 0)
        self.assertNotIn('control', impact(.1, s, s[:], target, cov))
        self.assertEqual(impact(.1, s, s.copy(), target, cov)['top'], 0)

    def test_slots(self):
        mask = np.ones(391, bool)
        target = np.arange(391) == 390
        self.assertIsNone(matching(mask, target, np.zeros(391)))
