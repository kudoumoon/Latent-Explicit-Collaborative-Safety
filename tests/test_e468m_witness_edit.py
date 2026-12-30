import unittest
import numpy as np

from experiments.E4_68M_relations.witness_edit import strict


class Match(unittest.TestCase):
    def test_two_history_support_and_terminal_energy(self):
        a = np.arange(4)
        b = a+4
        support = np.ones((2, 8))
        support[0, 1] = 3
        support[1, 6] = .49
        m = np.ones(4)
        n = np.array([2., 1., 1., 2.01])
        expected = [True, False, False, False]
        np.testing.assert_array_equal(strict(a, b, m, n, support), expected)
        np.testing.assert_array_equal(strict(b, a, n, m, support), expected)
