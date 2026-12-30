import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import quantile_draw as d


class Draw(unittest.TestCase):
    def test_discrete_mass(self):
        x = torch.tensor([[2.,0.,0.,1.],[1.,1.,3.,4.]])
        w = torch.tensor([[.5,0.,.25,.25],[0.,.5,.5,0.]])
        q = d.levels(x,w)
        torch.testing.assert_close(q[:,4],d.pf.median(x,w))
        self.assertEqual(q[0].tolist(),[0.,0.,1.,1.,1.,2.,2.,2.,2.])
        self.assertEqual(q[1].tolist(),[1.]*5+[3.]*4)

    def test_clock_and_sparse_roundtrip(self):
        n,s,k = 5,8,3
        torch.manual_seed(118)
        v = torch.rand(n,s)>.15
        xyz = torch.rand(n,s,3)-.5
        b = d.pf.sf.tb.Bank(v,v,v,v,v,v,torch.empty(n,4,s,1),
                            xyz,torch.diag(torch.tensor([1.,1.,0.])).expand(n,-1,-1),torch.rand(n,4,3))
        normal = torch.rand_like(xyz)
        base = torch.rand(n,3,s,3)
        q = torch.randn(n,2,s,k)
        hit = d.evaluate(b,normal,base,q,v)
        for i in range(k):
            for j in range(k):
                tmp = base.clone()
                tmp[:,0] = normal*q[:,0,:,i,None]
                tmp[:,1] = normal*q[:,1,:,j,None]
                gap = d.pf.sf.tb.clearance(xyz,tmp,b.plane,b.action)
                self.assertTrue(torch.equal((gap<-.001)&v[:,None],hit[...,i,j]))
        row, pack = d.encode(hit.numpy())
        out = np.zeros_like(hit.numpy()).reshape(-1,k*k)
        out[row] = np.unpackbits(pack,axis=1,count=k*k)
        np.testing.assert_array_equal(out.reshape(hit.shape),hit.numpy())
