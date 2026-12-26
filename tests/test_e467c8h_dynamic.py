import unittest

import numpy as np

from experiments.E4_67C8H_validity.dynamic import (
    ambiguity, components, crosses, decisions, pixel_changes)


class DynamicControlsTest(unittest.TestCase):
    def test_distinct_evidence_states(self):
        old = np.ones(6)
        new = np.array([1., 1.003, 1.4, .6, 0., .75])
        before = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
        after = np.array([1, 0, 0, 1, 0, 1], dtype=bool)
        got = pixel_changes(old, new, before, after)
        self.assertEqual(got, dict(old=5, tile=3, same=1, outside=1, farther=1, nearer=1, missing=1))

    def test_change_may_leave_action_dangerous(self):
        signals = dict(old=12, same=0, tile=0, full=4)
        d = decisions('PASS', signals)
        self.assertEqual(d, dict(V3='PASS', old='REJECT', same='PASS', tile='PASS', full='REJECT'))
        self.assertEqual(set(decisions('REJECT', signals).values()), {'REJECT'})
        self.assertEqual(decisions('UNKNOWN', signals)['tile'], 'UNKNOWN')

    def test_controls_from_same_observation(self):
        mixed = [[1, 0, 1, 1, 1], [0]*5, [0, 0, 1, 1, 1]]
        self.assertEqual(ambiguity(mixed), dict(units=3, versions=15, conflicts=2,
                                               forced_unknown=10, binary_errors_at_least=3))

    def test_projected_capsule(self):
        d = np.array([.9, .91, 2.])
        p = components(d, np.full(3, 415.5), np.full(3, 239.5))
        np.testing.assert_array_equal(crosses(p, [0., 1.], .4), [False, False, False])
        np.testing.assert_array_equal(crosses(p, [0., 1.], .6), [True, True, False])
