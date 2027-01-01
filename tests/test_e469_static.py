import unittest

import numpy as np

from experiments.E4_69_system.static import decision, rates


class TestStatic(unittest.TestCase):
    def test_ties(self):
        y = np.array([False, True, True, False])
        x = rates(np.full(4,.5), y)
        self.assertEqual(x['average_precision'], .5)
        self.assertEqual(x['auc'], .5)
        self.assertEqual(x['ece10'], 0)
        self.assertEqual(rates(y.astype(float), y)['average_precision'], 1.)
        self.assertEqual(rates(y.astype(float), y)['auc'], 1.)

    def test_out_of_range(self):
        for p in (np.nan, np.inf, -1., 2.):
            with self.assertRaises(ValueError):
                rates(np.array([.1,p]),np.array([True,False]))

    def test_no_local_authorization(self):
        base = np.array(['PASS','PASS','UNKNOWN','REJECT'])
        paid = np.array([[0,1,-1,-1],[1,0,-1,-1],[0,1,-1,-1]])
        self.assertEqual(list(decision(base,paid)),['REJECT','PASS','UNKNOWN','REJECT'])
        with self.assertRaises(ValueError):
            decision(base,paid[:,::-1])
        paid[2,0] = 1
        with self.assertRaises(ValueError):
            decision(base,paid)
