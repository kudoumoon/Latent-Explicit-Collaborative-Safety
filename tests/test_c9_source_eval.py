import json
import unittest

import numpy as np

from experiments.E4_67C9_motion.score_source import binding


class TestC9SourceEval(unittest.TestCase):
    def setUp(self):
        # Three rectangles. Two of the three parents belong to one scene.
        self.y = np.full((3, 3, 34), 2, dtype=int)
        self.y[:, 0, 2] = 1
        self.y[:, 1, 2] = 0
        self.y[:, :2, 3] = 0
        self.gate = np.ones_like(self.y, dtype=bool)
        self.scenes = ['private-A', 'private-A', 'private-B']
        self.counts = np.ones((3, 3), dtype=int)
        self.counts[:2, 0] = 2
        self.contrast = np.zeros_like(self.gate)
        self.h = np.full(self.y.shape, -1.)
        self.h[0, 0, 2] = 1.
        self.roll = self.h.copy()

    def run_panel(self):
        result = binding(dict(H_local=self.h, H_local_roll=self.roll), self.y, self.gate,
                         self.scenes, self.counts, self.contrast)
        self.assertNotIn('private-', json.dumps(result, allow_nan=False))
        return result['panels']

    def test_condition_on_support_only(self):
        self.contrast[0, 0, 2] = True
        self.contrast[1, 0, 3] = True
        self.roll[0, 0, 2] = -1.
        panels = self.run_panel()
        full = panels['full']
        self.assertEqual(full['n'], dict(rectangles=3, pairs=3, groups=3, scenes=2))
        self.assertEqual(full['primary_delta']['H_local_roll'], .25)
        subset = panels['distinct']
        self.assertEqual(subset['n'], dict(rectangles=2, pairs=2, groups=2, scenes=1))
        self.assertEqual(subset['primary_delta']['H_local_roll'], .5)
        self.assertEqual(subset['roll_changed']['pairs'], 1)
        self.assertEqual(subset['roll_alarm_flip']['pairs'], 1)

    def test_other_candidates_do_not_confer_support(self):
        self.contrast[:2, 0, 4] = True
        self.roll[:2, 0, 4] = 2.
        panels = self.run_panel()
        self.assertEqual(panels['full']['roll_changed']['rectangles'], 0)
        self.assertEqual(panels['multi']['n']['pairs'], 2)
        self.assertEqual(panels['distinct']['n']['pairs'], 0)
        self.assertIsNone(panels['distinct']['methods']['H_local']['primary'])
        self.assertIsNone(panels['distinct']['primary_delta']['H_local_roll'])

    def test_denominator_counts_once_per_pair(self):
        self.y[0, :2, 4] = 0
        self.contrast[0, 0, 2] = True
        self.roll[0, 0, 2] = 3.
        sub = self.run_panel()['distinct']
        self.assertEqual(sub['n'], dict(rectangles=2, pairs=1, groups=1, scenes=1))
        self.assertEqual(sub['roll_changed'], sub['n'])
        self.assertEqual(sub['roll_alarm_flip']['pairs'], 0)
        self.assertEqual(sub['primary_delta']['H_local_roll'], 0.)

    def test_cannot_exchange_a_single_source(self):
        self.roll[2, 0, 2] = 1.
        with self.assertRaisesRegex(ValueError, 'single track roll'):
            self.run_panel()
        self.roll = self.h.copy()
        self.contrast[2, 0, 2] = True
        with self.assertRaisesRegex(ValueError, 'source alignment'):
            self.run_panel()
