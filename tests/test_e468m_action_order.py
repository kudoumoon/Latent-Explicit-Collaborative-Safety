import unittest

import numpy as np

from experiments.E4_68M_relations.action_order import order_bound, cases, joint


class ActionOrder(unittest.TestCase):
    def test_hidden_history_order(self):
        x = np.array([[1,1],[1,0],[0,0]],bool)
        self.assertEqual(order_bound(x),(4,4))
        _,pairs,_ = cases(np.zeros(3),dict(danger=x,fixed=np.zeros_like(x)),np.ones(x.shape))
        self.assertEqual(pairs.shape,(0,4))
        self.assertEqual(joint(x.astype(float),pairs)['n'],0)

    def test_opposition_and_constant_actor(self):
        x = np.array([[1,0],[0,1],[0,0]],bool)
        self.assertEqual(order_bound(x),(4,3))
        label = dict(danger=x,fixed=np.zeros_like(x))
        _,pairs,equal = cases(np.zeros(3),label,np.ones(x.shape))
        self.assertEqual(equal.tolist(),[True])
        self.assertEqual(joint(x.astype(float),pairs)['both'],1)
        shared = np.repeat([[3.],[2.],[1.]],2,axis=1)
        self.assertEqual(joint(shared,pairs)['both'],0)
        self.assertEqual(joint(shared,pairs)['zero'],1)
        label['fixed'][0,0] = True
        self.assertEqual(len(cases(np.zeros(3),label,np.ones(x.shape))[1]),0)
