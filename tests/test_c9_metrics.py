import json
import unittest

import numpy as np

from experiments.E4_67C9_motion.metrics import evaluate


class TestC9Metrics(unittest.TestCase):
    def setUp(self):
        self.s = np.full((1, 3, 34), -1.)
        self.y = np.full(self.s.shape, 2, dtype=int)
        self.g = np.ones(self.s.shape, dtype=bool)
        self.scene = ['private-name']
        self.y[0, :2, 2] = [1, 0]
        self.y[0, :2, 3] = 0
        self.s[0, :, 2] = [1., -1., -1.]

    def panel(self, key='main', margin=False):
        out = evaluate(self.s, self.y, self.g, self.scene, margin=margin)
        self.assertNotIn(self.scene[0], json.dumps(out, allow_nan=False))
        return out[key]

    def test_signed_interaction_and_permutation(self):
        # Of six assignments, two put the only high score on the blocked row.
        m = self.panel()
        self.assertEqual(m['n']['rectangles'], 1)
        self.assertEqual(m['counts']['primary'], 1)
        self.assertEqual(m['rate']['four_correct'], 1.)
        self.assertAlmostEqual(m['rate']['permuted'], 1/3)
        self.assertEqual(m['complete_rectangle_means']['interaction'], 2.)
        # I > 0 alone can reward a falling score on the newly blocked road.
        self.s[0, 0, 2:4] = [-2., -3.]
        m = self.panel()
        self.assertEqual(m['counts']['i_positive'], 1)
        self.assertEqual(m['counts']['primary'], 0)

    def test_shared_offset_tie_and_missing(self):
        self.s[0, 0, 3] = 1. - 1e-10
        m = self.panel()
        self.assertEqual(m['counts']['tie'], 1)
        self.assertEqual(m['counts']['primary'], 0)
        self.s[0, 0, 2] = np.nan
        m = self.panel()
        self.assertEqual(m['counts']['missing'], 1)
        self.assertEqual(m['counts']['four_correct'], 0)
        self.assertEqual(m['counts']['b_any_alarm'], 1)
        self.assertEqual(m['rate']['primary'], 0.)
        self.assertIsNone(m['complete_rectangle_means']['delta_a'])

    def test_threshold_limits_and_static_filter(self):
        self.s[0, 0, 2] = 0.
        self.assertEqual(self.panel()['counts']['four_correct'], 1)
        self.assertEqual(self.panel(margin=True)['counts']['four_correct'], 0)
        self.g[0, 0, 2] = False
        self.assertIsNone(self.panel()['rate']['primary'])
        self.assertEqual(self.panel()['n']['pairs'], 0)
        self.g[0, 0, 2] = True
        self.y[0, 1, 3] = 2
        self.y[0, :2, [1, 11, 29]] = 0
        self.assertEqual(self.panel()['n']['rectangles'], 0)

    def test_reversal_counted_once_and_requires_ranking(self):
        self.y[0, :2, 0] = 0
        self.y[0, :2, 3] = 2
        self.y[0, :2, 10] = [0, 1]
        self.s[0, :2, 10] = [-1., 1.]
        for key in ('reverse', 'reverse_mirror', 'reverse_a0_free'):
            m = self.panel(key)
            self.assertEqual(m['n']['rectangles'], 1)
            self.assertEqual(m['counts']['primary'], 1)
        self.assertEqual(self.panel('reverse_a0_free')['n']['population_pairs'], 1)
        self.s[0, :2, 10] = [2., 3.]
        m = self.panel('reverse')
        self.assertEqual(m['counts']['b_falls'], 1)
        self.assertEqual(m['counts']['primary'], 0)

    def test_a0_full_length_only(self):
        self.y.fill(2)
        self.y[0, :, 0] = [1, 0, 0]
        self.y[0, :, 25] = 0
        self.y[0, :, 29] = 0
        self.y[0, :, 32] = [0, 1, 0]
        self.y[0, :, 33] = [1, 0, 0]
        self.assertEqual(self.panel('a0')['n']['rectangles'], 3)
        self.assertEqual(self.panel('a0')['n']['population_pairs'], 2)
        self.assertEqual(self.panel('a0_reverse')['n']['rectangles'], 1)
        self.assertEqual(self.panel('reverse_mirror')['n']['rectangles'], 1)

    def test_hierarchical_weights(self):
        self.scene = ['private-name', 'private-name', 'third']
        self.s, self.y, self.g = (np.repeat(a, 3, axis=0) for a in (self.s, self.y, self.g))
        self.s[1:] = 0
        # Group 0 has pairs 01 and 02. Pair 01 wins one of two. Pair 02 wins one.
        self.y[0, :2, 4] = 0
        self.s[0, 0, 4] = 3.
        self.y[0, 2, 2:4] = 0
        m = self.panel()
        self.assertEqual(m['n'], dict(rectangles=5, pairs=4, groups=3, scenes=2,
                                      population_pairs=9))
        self.assertEqual(m['by_group'][0]['primary'], .75)
        self.assertEqual(m['by_scene'][0]['primary'], .375)
        self.assertEqual(m['rate']['primary'], .1875)
        self.assertEqual(m['counts']['primary'], 2)

    def test_invalid_data_rejected(self):
        self.y[0, 0, 0] = 3
        with self.assertRaises(ValueError):
            self.panel()
        self.y[0, 0, 0] = 0
        self.s[0, 1, 2] = np.inf
        with self.assertRaises(ValueError):
            self.panel()
