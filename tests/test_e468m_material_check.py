import unittest

import numpy as np

from experiments.E4_68M_relations import material_check as m


class MaterialCheck(unittest.TestCase):
    def test_inverse_relationship_and_ties(self):
        got = m.joint_delta(np.array([1., -1., 1., 0.]), np.array([-1., 0., -1., 0.]))
        self.assertEqual(got, [[0, 1, 0], [0, 1, 0], [2, 0, 0]])

    def test_component_weight_and_missing_support(self):
        a = np.tile([[1.], [3.], [10.]], (1, 3))
        result = m.group_stats(a, np.array([7, 7, 8]), np.zeros_like(a, bool))
        self.assertEqual(result['macro_mm'], 6.)
        self.assertIsNone(result['supported_mm'])
        self.assertAlmostEqual(result['mm'], 14./3.)

    def test_double_success_requires_both_sides(self):
        base = np.zeros((2, 34), bool)
        pos = base.copy()
        pos[0, 0] = True
        owner = dict(ids=np.array([32, 33]), linked=np.zeros(2, bool), y=pos, contact=base)
        pair = np.array([[0, 1, 0]])
        out = m.alarms(pos, base, pair, owner)
        self.assertEqual(out['result']['remote_original']['fixed_pairs'], 1)
        self.assertEqual(out['changes'], [[32, 0, 1, 1, 0]])
        out = m.alarms(np.ones_like(base), pos, pair, owner)
        self.assertEqual(out['result']['all_all']['broken_pairs'], 1)
        self.assertEqual(out['result']['remote_original']['both'], 0)
