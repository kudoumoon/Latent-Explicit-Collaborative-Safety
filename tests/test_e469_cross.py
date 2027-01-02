import unittest
import numpy as np
from experiments.E4_69_system import cross


class Ranking(unittest.TestCase):
    def test_tie_and_paired_support(self):
        key = np.array([[1,1,1],[1,0,2],[2,1,1]])
        p = cross.paired(np.array([.1,.1,.2]),np.array([0.,1.,1.]),key)
        self.assertEqual(p['equal'],[1,1,0])
        self.assertEqual(p['cross_same_history'],[1,0,1])
        self.assertEqual(p['pure_length'],[0,0,0])

    def test_unseen_target_cannot_move_its_own_estimate(self):
        x = np.arange(9.)
        key = np.c_[36*(x//3),x*0,x%3].astype(int)
        def fit(y):
            return cross.forecast(key,np.arange(9),{'physical':np.outer(x,x)},{'z':x},y)[0]
        a,b = fit(x),fit(x+100*(x<3))
        for k in a:
            np.testing.assert_allclose(a[k][:3],b[k][:3])
