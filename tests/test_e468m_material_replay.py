import unittest

import numpy as np

from experiments.E4_68M_relations import material_replay as replay


class MaterialReplay(unittest.TestCase):
    def test_masked_maxima(self):
        bits = np.array([[[1, 1, 1], [0, 1, 0]]], bool)
        alt = np.array([[[1, 0, 1], [0, 0, 1]]], bool)
        priors = np.array([[[.8, .4, .7]], [[.6, .5, .4]], [[.5, .5, .4]]])
        self.assertEqual(replay.compare_support(bits, alt, priors), dict(
            rows=3, candidates=2, original=1, peak_candidates=1, peak_original=0))

    def test_seeds_can_disagree(self):
        x = np.array([[[1, 1]]], bool)
        y = np.array([[[0, 1]]], bool)
        p = np.array([[[.1, .2]], [[.9, .2]], [[.1, .1]]])
        self.assertEqual(replay.compare_support(x, y, p)['peak_original'], 1)

    def test_roster(self):
        keys = {replay.identity(a, m, s) for a in replay.mr.ARMS
                for m in replay.mr.MODES for s in replay.routes(a)}
        self.assertEqual(len(keys), 44)
        self.assertIn('hy_mirror_post', keys)
        self.assertIn('hy_relative_wrong', keys)
        self.assertNotIn('geometry_relative_wrong', keys)
