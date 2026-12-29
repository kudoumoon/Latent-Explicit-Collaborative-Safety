import unittest
import numpy as np

from experiments.E4_67C14_relations import attrition as a


class AttritionTest(unittest.TestCase):
    def test_competition_and_zero_fills(self):
        valid = np.ones((1, 12*15), bool)
        ids = np.where(np.arange(valid.size) % 15 < 12)[0][None]
        z = np.zeros(valid.shape)
        z[0, :13] = 1.
        p = np.zeros((1, 4, z.size), bool)
        p[0, np.arange(3), [12, 15, 29]] = True
        x = dict(valid=valid, score=z, positive=z, negative=0*z,
                 patch_valid=valid, in_view=valid)
        m = np.zeros((2, 1, 4), bool)
        m[1, 0, -1] = True
        role = np.zeros_like(valid, dtype=int)
        s, counts = a.diagnosis(x, ids, p, role, m)
        self.assertEqual(counts['boundary_slots'], 12)
        self.assertEqual(counts['zero'], 132)
        for i, key in enumerate(['positive_lost', 'only_zero', 'no_positive_lost']):
            self.assertEqual(np.flatnonzero(s[key]).tolist(), [i])
        self.assertFalse(s['moving_proxy'].any())
        self.assertTrue(s['cut_off_tie'][0, 0])

    def test_fixed_budget_expected_coverage(self):
        count = np.zeros((3, 12), int)
        count[1, 0] = 1
        count[2, 0] = 1560
        np.testing.assert_allclose(a.random_hits(count), [0., 12/1560, 1.])
