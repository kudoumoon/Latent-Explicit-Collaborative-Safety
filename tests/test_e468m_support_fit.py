import unittest

import numpy as np

from experiments.E4_68M_relations import support_fit as f, support_score as s


class SupportTest(unittest.TestCase):
    def test_monotone_subadditive(self):
        p = np.array([[[True], [False], [True], [False]]])
        q = np.array([[[False], [True], [True], [False]]])
        value = f.pool(p, q, np.ones((1, 1, 1))) @ np.array([1., 2., 3.])
        np.testing.assert_array_equal(value[0], [4., 5., 6., 0.])

    def test_pair_roll_preserves_trajectory(self):
        x = np.arange(54).reshape(1, 3, 6, 3)
        valid = np.ones((1, 6), bool)
        valid[0, 3] = False
        normal = f.movement(x, valid)
        np.testing.assert_array_equal(normal[0, 3], [1., 0., 0.])
        shift = f.movement(x, valid, True)
        np.testing.assert_array_equal(shift[0], normal[0, [4, 5, 0, 3, 1, 2]])
        np.testing.assert_array_equal(f.movement(-x, valid), normal)

    def test_no_information_from_extra_histories_or_fixed_danger(self):
        x = np.ones((9, 4, 2))
        x[:, :, 1] = 0.
        code = np.tile(np.array([0, 1, 2, 3]), (6, 1))
        raw, params = f.train(x, code)
        x[:, [1, 3]] = 20.
        x[6:] = 100.
        changed, ref = f.train(x, code)
        self.assertEqual(params, ref)
        self.assertEqual(params['coeff'][1], 0.)
        self.assertTrue((changed[6:] == 1).all())
        self.assertTrue((raw > 0).all())

    def test_preserve_requested_action(self):
        delta = dict.fromkeys(s.GUARD, [0, 0])
        delta.update(miss=[3, 1], mixed_exact=[1, 0])
        self.assertTrue(s.gate(delta))
        self.assertFalse(s.gate(dict(delta, original_miss=[1, 1])))
        self.assertFalse(s.gate(dict(delta, false_contact=[0, 1])))
        self.assertFalse(s.gate(dict(delta, mixed_exact=[1, 1])))
