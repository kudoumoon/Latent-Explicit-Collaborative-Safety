from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from experiments.E4_15_revisit import metrics


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        # At every reference frame, one spatial channel changes by 2.
        t = np.zeros((2, 4, 1, 2), dtype=np.float32)
        t[0, :, 0, 0] = 2.
        self.pred = {}
        self.target = {}
        for seed, s in product(metrics.SEEDS, metrics.SIDES):
            self.target[seed, s, 0] = t*0
            self.target[seed, s, 1] = t
            for w, n in product('OLRB', (0, 1)):
                present = w in (s[0].upper(), 'B')
                # Predicted velocities are the negative of the desired change.
                self.pred[seed, w, s, n] = t*(n+3)-int(present)*t

    def get(self):
        return [metrics.contrast(self.pred, self.target, *key)
                for key in product(metrics.SEEDS, metrics.SIDES, (0, 1), (0, 1))]

    def test_sign_and_aggregation(self):
        rows = self.get()
        d = metrics.aggregate(rows)
        self.assertTrue(d['passed'])
        self.assertEqual(d['ci95'], [1., 1.])
        self.assertEqual(d['total']['contributions'], [.25]*4)
        self.assertEqual(d['total']['match'], 1.)
        self.assertEqual(d['total']['away'], 0.)
        self.assertEqual(d['total']['n'], 96)
        for k in self.pred:
            self.pred[k] = -self.pred[k]
        d = metrics.aggregate(self.get())
        self.assertFalse(d['passed'])
        self.assertEqual(d['ci95'], [-1., -1.])

    def test_history_only_and_missing(self):
        for seed, w, n in product(metrics.SEEDS, 'OLRB', (0, 1)):
            self.pred[seed, w, 'right', n] = self.pred[seed, w, 'left', n]
        rows = self.get()
        d = metrics.aggregate(rows)
        self.assertFalse(d['passed'])
        self.assertEqual(d['ci95'], [0., 0.])
        with self.assertRaises(ValueError):
            metrics.aggregate(rows[1:]+[rows[1]])
        bad = deepcopy(rows)
        bad[0]['interaction'] = 1.
        with self.assertRaises(ValueError):
            metrics.aggregate(bad)
        self.target[metrics.SEEDS[0], 'left', 1] *= 0.
        with self.assertRaises(ValueError):
            self.get()

    def test_all_direction_gates(self):
        original = deepcopy(self.pred)
        for failure in ('both_negative', 'left', 'seed_zero'):
            for k, v in original.items():
                _, w, action, n = k
                if failure == 'both_negative':
                    # Add a larger, negative, action-independent effect.
                    self.pred[k] = v + 2*dict(O=0, L=1, R=1, B=2)[w]*self.target[k[0], action, 1]
                else:
                    bad = (action == 'left') if failure == 'left' else (n == 0)
                    self.pred[k] = v*(-.25 if bad else 1.)
            result = metrics.aggregate(self.get())
            self.assertGreater(result['ci95'][0], 0.)
            self.assertFalse(result['passed'])
