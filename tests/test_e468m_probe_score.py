import unittest

import numpy as np

from experiments.E4_68M_relations import probe_score as ps


class TestProbeScore(unittest.TestCase):
    def test_reused_actions_and_ties(self):
        pairs = {k: np.array([[0, 0, 1, 0], [0, 0, 2, 0]]) for k in ('swap','alt','release')}
        result = ps.ordering(np.array([[-.3], [-.3], [-.7]]), pairs)
        np.testing.assert_array_equal(result['swap_peak_win'][1], [False, True])
        np.testing.assert_array_equal(result['release_peak_tie'][1], [True, False])

    def test_seed_peak_before_mean(self):
        x = np.array([[[-.1,-.9]], [[-.7,-.2]]])
        self.assertAlmostEqual(x.max(-1).mean(0)[0], -.15)
        self.assertNotEqual(x.mean(0).max(), x.max(-1).mean(0)[0])
