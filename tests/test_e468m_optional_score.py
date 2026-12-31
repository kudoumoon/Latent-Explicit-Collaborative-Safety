import unittest
import numpy as np

from experiments.E4_68M_relations import optional_score as op


class Score(unittest.TestCase):
    def test_equal_components(self):
        v = np.array([[1., 0.], [1., 1.], [0., 0.]])
        sel = np.ones_like(v, bool)
        c = np.array([0, 1, 1])
        self.assertEqual(op.macro(v, c, sel)['mean'], .5)
        self.assertIsNone(op.macro(v, c, ~sel)['mean'])

    def test_no_row_wrap(self):
        v = np.zeros((1, 1, 1560, 3))
        ok = np.zeros(v.shape[:-1], bool)
        ok[..., 51] = True
        near = op.coverage(v, np.array([0, 0]), np.array([52, 51]), ok, np.zeros((2, 1, 3)))
        self.assertEqual(near.tolist(), [[False], [True]])

    def test_transitions(self):
        b = np.array([True, True, False])
        r = op.alarms(~b, b, np.array([True, False, False]), np.array([False, False, True]), True)
        self.assertEqual(r['errors'], [1, 0, 1])
        self.assertEqual(r['lost'], [1, 1, 0])
        self.assertEqual(r['gained'], [0, 0, 1])
