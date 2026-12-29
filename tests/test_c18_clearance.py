import unittest

import numpy as np

from experiments.E4_67C18_validity import clearance as c


class ClearTest(unittest.TestCase):
    def test_far_wall(self):
        response = c.assess(c.SENSORS['full'], np.full(832, 3.), (0., 1.), .8)
        self.assertEqual(response[:2], ('NONPENETRATION', 0))

    def test_sparse_is_not_clear(self):
        state = c.assess(c.SENSORS['low'], np.full(80, 3.), (0., 1.), .8)
        self.assertEqual(state[0], 'UNKNOWN')

    def test_obstacle(self):
        depth = np.full(832, 3.)
        depth[411:418] = .85
        self.assertEqual(c.assess(c.SENSORS['full'], depth, (0., 1.), .8)[0], 'PENETRATION')
        self.assertEqual(c.assess(c.SENSORS['full'], depth, (0., 1.), .4)[0], 'PENETRATION')

    def test_locality(self):
        x = np.array([[['PASS', 'REJECT', 'UNKNOWN']]])
        y = np.array([[['PENETRATION', 'NONPENETRATION', 'UNKNOWN']]])
        m = np.array([[[False, True, False]]])
        self.assertEqual(c.decide(x, y, m, False).tolist(), [[['PASS', 'PASS', 'UNKNOWN']]])
        self.assertEqual(c.decide(x, y, m, True).tolist(), [[['REJECT', 'PASS', 'UNKNOWN']]])
