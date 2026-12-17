"""Small synthetic projections, without loading any model or research data."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

from experiments.E4_18_denoise import metrics


class DenoiseProjectionTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1., 5., dtype=np.float32).reshape(1, 4, 1, 1)
        self.target = {(seed, side, bit): self.t*(bit+1)
                       for seed, side, bit in product(metrics.revisit.SEEDS, ('left', 'right'), (0, 1))}
        self.final = self.states(1)
        self.left = self.states(3)
        self.right = self.states(-1)

    def states(self, strength):
        data = {}
        for seed, world, side, n in product(metrics.revisit.SEEDS, 'OLRB', ('left', 'right'), (0, 1)):
            matched = world in ('B', side[0].upper())
            # Every wall adds two units, even when not matched to the action.
            common = 2*dict(O=0, L=1, R=1, B=2)[world]
            data[seed, world, side, n] = self.t*(common+strength*matched+10+n)
        return data

    def evaluate(self):
        return metrics.evaluate(self.final, self.left, self.right, self.target)

    def test_direction_anchor_weight_and_recount(self):
        rows, summary = self.evaluate()
        self.assertTrue(summary['joint'])
        self.assertFalse(summary['right']['passed'])
        self.assertEqual(summary['controlled']['total']['n'], 96)
        self.assertEqual(summary['controlled']['ci95'], [1., 1.])
        self.assertEqual(rows['controlled'], rows['final'])
        first = rows['controlled'][0]
        self.assertEqual(first['match'], 3.)
        self.assertEqual(first['away'], 2.)
        self.assertEqual(first['match_dots'], [3., 12., 27., 48.])
        self.assertEqual(first['contributions'], [1/30, 4/30, 9/30, 16/30])
        rows['left'].reverse()
        self.assertEqual(summary, metrics.recount(json.loads(json.dumps(rows, allow_nan=False))))
        json.dumps(summary, allow_nan=False)

    def test_joint_requires_both(self):
        for x, y in ((-1, 1), (1, -1), (1, 0)):
            self.final = self.states(x)
            self.left = self.right = self.states(y)
            _, summary = self.evaluate()
            self.assertFalse(summary['joint'])
            self.assertEqual(summary['final']['passed'], x > 0)
            self.assertEqual(summary['controlled']['passed'], y > 0)

    def test_inconsistent_projections(self):
        rows, _ = self.evaluate()
        for field, value in [('match', 42.), ('interaction', 1.), ('reference_sq', 15.),
                             ('dot', np.inf), ('away_dots', [0.]*4)]:
            bad = deepcopy(rows)
            bad['left'][0][field] = value
            with self.assertRaises(ValueError):
                metrics.recount(bad)
        # A valid single-anchor panel cannot be supplied as the pooled one.
        with self.assertRaisesRegex(ValueError, 'anchor mean'):
            metrics.recount({**rows, 'controlled': rows['left']})
        with self.assertRaises(ValueError):
            metrics.recount({**rows, 'final': rows['final'][1:]})
        with self.assertRaises(ValueError):
            metrics.recount({**rows, 'right': rows['right'] + rows['right'][:1]})

    def test_invalid_tensors(self):
        key = next(iter(self.final))
        for x in [self.t.astype(np.float64), self.t[:, :1], self.t*np.nan]:
            with self.assertRaises(ValueError):
                metrics.evaluate({**self.final, key: x}, self.left, self.right, self.target)
        bad = {k: self.t for k in self.target}
        with self.assertRaisesRegex(ValueError, 'reference contrast'):
            metrics.evaluate(self.final, self.left, self.right, bad)
