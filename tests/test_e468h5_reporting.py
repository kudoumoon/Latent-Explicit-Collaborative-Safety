import unittest

import numpy as np

from experiments.E4_68H5_update.evaluate import effect, paired_table, triples


class Reporting(unittest.TestCase):
    def test_pairs_and_stability(self):
        y = np.zeros((39, 34), dtype=bool)
        y[0, 0] = True
        p = .1 + .8*y
        contact = np.zeros_like(y)
        before = np.full_like(p, .1)
        contact[2, 1] = True
        p[2, 1] = .5
        t = triples(p, y)
        self.assertEqual([t[k] for k in ('vary', 'stable', 'both_rank', 'both_class',
                                         'all_stable_right')], [1, 441, 1, 1, 440])
        self.assertAlmostEqual(t['brier_level'] + t['brier_within'], ((p-y)**2).mean())
        delta = effect(p, before, y, contact, y)
        self.assertEqual(delta['stable']['new_false'], 1)
        self.assertEqual(delta['varying']['recovered'], 1)
        score = paired_table(y, contact, dict(before=before, measured=p))
        self.assertEqual(score['alert']['overall']['candidate']['contact_false_alerts'], 1)
        self.assertIsNone(score['decision'])
