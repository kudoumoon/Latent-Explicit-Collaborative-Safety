import unittest

import numpy as np

from experiments.E4_22_keys.score import describe, judgment, signed, stats, validate


class FrozenTests(unittest.TestCase):
    def test_directions(self):
        values = dict(LL=4, LR=1, RL=3, RR=2)
        self.assertEqual(signed(values, 'L'), (2, -2))
        self.assertEqual(signed(values, 'R'), (-2, 2))

    def test_missing(self):
        validate(dict(ref=0, length=2, p=None, e=None, dot=0, cell='V'))
        with self.assertRaises(ValueError):
            validate(dict(ref=0, length=2, p=0, e=0, dot=0, cell='V'))
        self.assertIsNone(stats([1]*11 + [None], np.arange(12)[None, :])['ci'])

    def test_residual(self):
        validate(dict(ref=2, length=5, p=1.5, e=2, dot=6, cell='K'))
        with self.assertRaises(ValueError):
            validate(dict(ref=2, length=5, p=1.5, e=0, dot=6, cell='K'))

    def test_joint_gate(self):
        draws = np.arange(12)[None, :]

        def result(sign):
            return describe(np.full((12, 2, 2), sign), draws)

        metrics = {c+'_'+k: result(-1 if k.startswith('T') else 1)
                   for c in 'WJKV' for k in ('S', 'T', 'S_raw', 'T_raw', 'p', 'gap')}
        metrics.update({'V-K_p': result(1), 'V-K_dot': result(1)})
        self.assertEqual(judgment(metrics)['attribution'], 'V')
        metrics['V-K_dot']['cross']['RR']['mean'] = 0
        self.assertIsNone(judgment(metrics)['attribution'])
        metrics.update({'V-K_p': result(-1), 'V-K_dot': result(-1)})
        self.assertEqual(judgment(metrics)['attribution'], 'K')
        metrics['J_gap'] = result(-1)
        self.assertIsNone(judgment(metrics)['attribution'])
