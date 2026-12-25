import unittest

import numpy as np

from experiments.E4_67C7A_registration.score import ARMS, ROLLS, own, summarize


class TestScoring(unittest.TestCase):
    def test_exclusive(self):
        support = np.array([[True, False, True], [False, True, True]])
        positions = np.array([[0, 1], [1, 0], [0, 2]])
        success, eligible, shared = own(support, 0, 1, positions)
        np.testing.assert_array_equal(success, [True, False, False])
        self.assertTrue(eligible and shared)

    def test_group_and_shifts(self):
        names = [arm+'/'+v for arm in ARMS for v in ('full', *ROLLS)]
        x = np.zeros((3, len(names)))
        x[:2, 0] = 1
        x[:, 1] = 1
        t = summarize(x, np.array([1, 1, 2]), names)['methods']
        self.assertEqual(t['joint/full']['macro'], .5)
        self.assertAlmostEqual(t['joint/near']['micro'], 1/6)
        self.assertAlmostEqual(t['joint/avg']['joint']['delta'], .5-1/25)
        np.testing.assert_allclose(t['joint/avg']['joint']['leave'], [-1/25, 24/25])
        self.assertEqual(t['joint/far']['total'], 0)
