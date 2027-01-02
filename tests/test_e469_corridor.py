import unittest
import numpy as np
from experiments.E4_69_system import corridor as c


class CausalTube(unittest.TestCase):
    def test_projection(self):
        z = np.zeros((360,1))
        z[0,0] = 1.
        d,p = c.physical(z,[0],np.eye(3),np.eye(4),np.zeros(3),np.array([0.,-1.]))
        np.testing.assert_allclose(d,1.-c.T/24)
        self.assertEqual(c.paired((d,p),(d,p),17,0.,0.)['j'],21)

    def test_joint_time(self):
        a = np.ones(25)
        b = np.ones(25)
        a[18] = b[19] = .01
        self.assertIsNone(c.paired((a,c.T),(b,c.T),14))
        b[18] = .198
        self.assertIsNone(c.paired((a,c.T),(b,c.T),14))
        self.assertEqual(c.paired((a,c.T),(b,c.T),14,0.,0.)['lead'],0)

    def test_first_only_and_drop(self):
        z = dict(hits=[dict(t=t,lead=1) for t in (3,4,5)])
        c.score(z,dict(label='BLOCK',issue=[8,9]))
        self.assertFalse(z['timely'])
        self.assertFalse(z['stable1'])
        c.score(z,dict(label='BLOCK',issue=[7,8,9]))
        self.assertTrue(z['stable1'])
        self.assertFalse(z['stable2'])
