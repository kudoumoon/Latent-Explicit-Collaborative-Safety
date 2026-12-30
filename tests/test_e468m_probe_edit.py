import unittest

import numpy as np

from experiments.E4_68M_relations import probe_edit as pe


class ProbeEdit(unittest.TestCase):
    def test_robust_groups_no_contact_optimism(self):
        a = np.array([[True, True, True, True, False]])
        lo = np.array([[-.009, -.001, .001, .002, np.nan]])
        g = pe.classify(a, lo, lo.copy())
        np.testing.assert_array_equal(g, [[0, 2, 2, 1, 3]])
        np.testing.assert_array_equal(pe.paired_groups(g, g), [[2, 2, 2, 1, 3]])
        np.testing.assert_array_equal(pe.paired_groups(g, np.array([[1, 1, 1, 1, 3]])),
                                      [[0, 2, 2, 1, 3]])

    def test_switch_all_groups_and_missing_groups(self):
        g = np.array([[1, 0, 2, 1], [3, 3, 3, 3]])
        x = np.array([[-.2, -.4, -.5, -.6], [-.5, -.5, -.9, -.2]])
        y = np.array([[-.9, -.3, -.8, -.1], [-.4, -.9, -.4, -.9]])
        peaks = pe.combinations(x, y, g)
        for key in range(16):
            np.testing.assert_array_equal(peaks[:, key],
                                          np.where(key & (1 << g), y, x).max(-1))
        self.assertEqual(peaks[1, 7], peaks[1, 0])

    def test_gain_modes_and_alternatives(self):
        x = np.zeros((4, 2, 16))
        x[..., -1] = [[.5, 0.], [0., -.5], [.25, -.25], [0., 0.]]
        x[..., 1] = x[..., -1]
        x[..., 2] = x[..., -1]
        x[..., 14] = x[..., -1]
        r = pe.ordering(x)
        self.assertEqual((r['gained'],r['only_danger_up'],r['only_legal_down'],r['both_help']),
                         (3,1,1,1))
        self.assertEqual(r['by_group']['physical'],dict(alone=3,necessary=0,both=0))
