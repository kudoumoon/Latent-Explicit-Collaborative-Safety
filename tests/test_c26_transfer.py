import unittest

import numpy as np
from experiments.E4_67C26_update import transfer as t


class Intervention(unittest.TestCase):
    def test_norm(self):
        h = np.random.default_rng(2601).normal(size=(2,18,2,5))
        data = dict(h=h, index=np.broadcast_to(np.arange(18).reshape(2,1,9),(2,2,3,9)).reshape(2,6,9))
        data.update({k:np.zeros((2,6)) for k in ('segment','geo','mask','moves')})
        truth = np.arange(9)%2 == 1
        choice = t.matched(h[0,9:]-h[1,9:],truth,np.arange(9))
        self.assertEqual(choice[0],7)
        self.assertFalse(truth[choice[1]])
        arms = t.changes(data,0,1,1,truth,choice)
        self.assertAlmostEqual(*[np.linalg.norm(arms[k]['h']-h[0]) for k in ('target','control')])
        np.testing.assert_array_equal(arms['target']['h'][:9],h[0,:9])
        np.testing.assert_array_equal(arms['first_slot']['h'][:,1],h[0,:,1])

    def test_sign(self):
        z = np.ones((3,9,6))
        z[:,7,1] = -1.
        for arm in (0,1):
            row = t.summary(z*(1-2*arm),np.ones(3,int),arm)
            self.assertEqual(row['selective'],3)
            self.assertEqual(row['arms']['target']['changed_correct'],3)
