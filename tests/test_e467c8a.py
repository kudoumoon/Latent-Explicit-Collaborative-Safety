"""Unit fixtures for axis orientation and signed differences. No research samples."""
from itertools import permutations
import math
import unittest

from experiments.E4_67C8A_quartets.run import response, roles


class TestQuartets(unittest.TestCase):
    def test_orientation_invariant(self):
        labels = {'x': ['FREE', 'BLOCK'], 'y': ['FREE', 'FREE']}
        for h in permutations(labels):
            for a in permutations((0, 1)):
                self.assertEqual(roles(labels, h, a),
                                 (('y', 1), ('y', 0), ('x', 1), ('x', 0)))

    def test_excludes_contact_both_block_and_neither(self):
        for row in [['BLOCK', 'CONTACT'], ['BLOCK', 'BLOCK'], ['FREE', 'FREE']]:
            self.assertIsNone(roles([row, ['FREE', 'FREE']], [0, 1], [0, 1]))

    def test_no_reused_axis_or_nonfinite(self):
        with self.assertRaises(ValueError):
            roles([], [0, 0], [1, 2])
        for z in [math.inf, -math.inf, math.nan]:
            with self.assertRaises(ValueError):
                response([0., 0., z, 0.])

    def test_b_alone_can_drive_difference(self):
        r = response([-2., 1., -2., -1.])
        self.assertEqual((r['D'], r['da'], r['db']), (2., 0., -2.))
        self.assertEqual((r['flip_a'], r['flip_b']), (0, -1))
        self.assertFalse(r['larger_a'])
        self.assertLess(r['plus_gap'], 0.)

    def test_common_shift_and_fixed_threshold(self):
        r = response([-1., -2., 0., -1.])
        self.assertEqual(r['alarm'], [0, 0, 1, 0])
        self.assertEqual((r['da'], r['db'], r['D']), (1., 1., 0.))
        self.assertEqual(r['probability'][2], .5)
        self.assertEqual(r['flip_a'], 1)

    def test_risk_logit_is_not_negated(self):
        r = response([-1000., 0., 1000., 0.])
        self.assertEqual(r['probability'], [0., .5, 1., .5])
        self.assertTrue(r['larger_a'])
        self.assertEqual(r['D'], 2000.)
