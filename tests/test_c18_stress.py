import unittest

import numpy as np

from experiments.E4_67C18_validity.stress import pairs, evaluate, decisions
from experiments.E4_67C17_intent.transfer import MODES


class StressTest(unittest.TestCase):
    def test_pair_denominators(self):
        self.assertEqual(pairs(np.array([.1, 0., -1., -1.]), np.array([0, 1, 1, -1])),
                         dict(pairs=3, win=1, tie=1))

    def test_no_measurement_no_change(self):
        shape = (108, 2, 3)
        d = dict(base=np.full(shape, 'PASS'))
        raw = dict(risk=np.ones(shape), request=np.ones(shape, bool),
                   rank=np.zeros(shape, int), alert=np.ones(shape, bool))
        pred = {k+'_'+s: v for k in MODES for s, v in raw.items()}
        replies = np.zeros((108, 2, 9, 3))
        locked = decisions(d['base'], pred, {}, replies)
        self.assertEqual(len(locked), len(MODES))
        table = evaluate(d, pred, replies, np.full(shape, 'PENETRATION'), locked)
        for value in table.values():
            self.assertEqual(value['unsafe_pass'], 648)
            self.assertEqual(value['fixed'], 0)
