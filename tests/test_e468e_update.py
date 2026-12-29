import unittest
import numpy as np
import torch
from experiments.E4_68E_foresight import update as u


class FirstReply(unittest.TestCase):
    def test_each_reply_in_isolation(self):
        torch.manual_seed(2)
        h = torch.randn(3,9,4,2,2048,dtype=torch.double)
        g = torch.randn(3,25,dtype=torch.double)
        r = torch.randn(3,3,len(u.FIELDS),dtype=torch.double)
        for arm in u.ARMS:
            m = u.Update(arm).double()
            b, a = m(h,g,r)
            new = r.clone()
            new[:,1] += 3.
            p, q = m(h,g,new)
            self.assertTrue(torch.equal(b,p))
            self.assertTrue(torch.equal(a[:,[0,2]],q[:,[0,2]]))
            self.assertFalse(torch.equal(a[:,1],q[:,1]))
            if arm=='geometry':
                self.assertTrue(torch.equal(a,m(-h,g,r)[1]))
            if arm=='unsigned':
                self.assertTrue(torch.equal(a,m(h.flip(-2),g,r)[1]))
            u.loss(b,a,a.exp().detach()).backward()

    def test_exclude_closed_and_separate_worlds(self):
        s = np.array([[5.,1.],[1.,3.],[4.,5.],[6.,2.]])
        m = np.ones_like(s,dtype=bool)
        m[0,0] = False
        r = u.rank(s,m,np.array([0,0,1,1]))
        np.testing.assert_array_equal(r,[[0,2],[1,1],[2,1],[1,2]])

    def test_pairs_must_still_be_open(self):
        v = np.array([[[.1,.2,.3,.4],[.5,.1,.2,.2],[.1,.3,.1,.5],[.1,.3,.4,.2]]])
        y = np.eye(4,dtype=bool)[[0,1,2]][None]
        result = u.compare(v,np.array([[True,True,False]]),y)
        self.assertEqual(result['before']['ties'],1)
        self.assertEqual(result['after']['pairs'],1)
        self.assertEqual(result['after']['wins'],1)
