import unittest
import numpy as np
from experiments.E4_69_system import coalition as c


class Packets(unittest.TestCase):
    def test_index(self):
        self.assertEqual(c.SETS.shape,(70,4))
        self.assertTrue(np.all(np.diff(c.SETS,axis=1)>0))
        self.assertEqual(len(set(map(tuple,c.SETS))),70)

    def test_alignment(self):
        p = dict(cols=list(range(8)),q=.5,z=[1.]*8)
        r = dict(p,t=.725,q=.735)
        self.assertEqual(c.geometry(p,r,2).shape,(42,))
        with self.assertRaises(ValueError):
            c.geometry(p,dict(r,cols=p['cols'][::-1]),2)
        for k in c.select_geometry(r).values():
            self.assertIn(k,range(70))

    def test_fit_disjoint(self):
        x = {'physical':np.arange(6.)[:,None]}
        y = np.ones((6,70))
        y[-1] = 0
        model = c.learn(x,y,np.arange(5),'physical')
        np.testing.assert_allclose(c.predict({'physical':x['physical'][-1]},model),1.)
