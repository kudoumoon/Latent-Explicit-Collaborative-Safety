import unittest
import numpy as np

from experiments.E4_67C26_update import cross


class Crossover(unittest.TestCase):
    def test_site_specific_gate_and_mask(self):
        q = np.array([[.8,.2],[.6,.7],[1.,.4],[.1,.1]])
        y = np.array([False, True, False, False])
        use = np.array([True,True,False,True])
        own = q.max(1)
        other = cross.serve.pick(q,np.array([1,1,0,1]))
        self.assertEqual(cross.wave(own,y,use,[1])['1']['expected'],0)
        self.assertEqual(cross.wave(other,y,use,[1])['1']['expected'],1)
        self.assertFalse(((other >= .5) & (own < .5)).any())
