import unittest
import numpy as np
from experiments.E4_68M_relations import choice_null as cn


class NullTest(unittest.TestCase):
    def test_shared_and_paired(self):
        x = np.array([0, 1, 1, 2])
        a = np.array([4, 5, 11, 13])
        b = np.array([8, 9, 11, 0])
        out = cn.options(x, a, b, reps=20)
        np.testing.assert_array_equal(out['g36_h24'][0], [8, 9, 11, 1])
        np.testing.assert_array_equal(out['h36_g24'][0], [4, 5, 11, 12])
        for row in out['permute']:
            np.testing.assert_array_equal(np.sort(row), a)
            self.assertEqual(row[3], 13)
        np.testing.assert_array_equal(out['uniform'], cn.options(x, a, b, 20)['uniform'])

    def test_compare_both(self):
        d = np.arange(41) == 0
        r = np.arange(41) >= 16
        x = np.zeros((3, 2, 41), bool)
        x[:, :, 0] = True
        x[1, 1, -13:] = True
        x[2, 0, 0] = False
        result = cn.report(dict(hy=x[:1], test=x, groups=np.array([[13, 806]]),
                                codes_test=np.array([[13], [7], [0]])), ['test'], d, r)
        self.assertEqual(result['test']['both_gates'], 1)
        self.assertEqual(result['test']['preserve_both'], 2)
        self.assertEqual(result['test']['at_least_hy'], 1)
