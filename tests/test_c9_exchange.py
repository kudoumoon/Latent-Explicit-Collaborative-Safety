import unittest

import numpy as np

from experiments.E4_67C9_motion.exchange import transitions, versions


class ExchangeTests(unittest.TestCase):
    def test_constant_or_no_sources(self):
        base = np.array([-2., 1.])
        for j in range(4):
            x = versions(base, np.arange(j*2).reshape(j, 2), np.ones(j))
            np.testing.assert_array_equal(x[0], x[1])
            np.testing.assert_array_equal(x[0], x[2])

    def test_two_and_three_sources(self):
        for j in (2, 3):
            c = np.arange(j, dtype=float)
            v = versions(np.zeros(j), np.eye(j), c)
            np.testing.assert_array_equal(v[0], c)
            np.testing.assert_array_equal(v[1], np.roll(c, 1))
            np.testing.assert_array_equal(v[2], np.full(j, c.mean()))

    def test_matching_totals_can_hide_churn(self):
        s = np.array([[[0., -1.]], [[-1., 1.]]])
        y = transitions(s, s[::-1], np.ones_like(s, bool), ['q', 'p'])
        self.assertEqual((y['added'], y['removed'], y['net']), (2, 2, 0))
        self.assertEqual(y['leave_one_net'], [0, 0])
