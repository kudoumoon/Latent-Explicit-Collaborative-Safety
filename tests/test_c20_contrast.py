import unittest

import numpy as np

from experiments.E4_67C20_data.contrast import indicators


class MatchedActions(unittest.TestCase):
    def test_equal(self):
        bank = np.tile([0., 0., 1.], (34, 1))
        bank[1] = 0.
        bank[2] = [1., 0., 0.]
        y = [['FREE', 'FREE', 'FREE', 'BLOCK'] + ['CONTACT']*30,
             ['BLOCK', 'FREE', 'BLOCK', 'FREE'] + ['CONTACT']*30]
        v = indicators(bank, y)
        self.assertEqual(v['contacts'], 60)
        self.assertTrue(v['pairs'][0]['reverse_equal'])
        self.assertFalse(v['pairs'][0]['stable_equal'])
        bank[2] *= .5
        p = indicators(bank, y)['pairs'][0]
        self.assertTrue(p['reverse'])
        self.assertFalse(p['reverse_equal'])

    def test_stable(self):
        bank = np.tile([0., 0., 1.], (34, 1))
        bank[1] = 0.
        bank[2] = [1., 0., 0.]
        y = [['BLOCK', 'FREE', 'FREE'] + ['FREE']*31,
             ['FREE', 'FREE', 'BLOCK'] + ['FREE']*31]
        p = indicators(bank, y)['pairs'][0]
        self.assertTrue(p['stable_equal'])
        self.assertFalse(p['reverse'])
