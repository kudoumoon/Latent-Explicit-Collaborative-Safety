import unittest
import numpy as np
import torch
from experiments.E4_68M_relations import plane_fit as m


class TestPlaneFit(unittest.TestCase):
    def test_distribution_score(self):
        d = torch.tensor([[2.,-1.,0.],[1.,1.,3.]])
        p = torch.tensor([[.2,.6,.2],[.2,.3,.5]], requires_grad=True)
        truth = torch.tensor([-.1, 1.])
        naive = ((d-truth[:,None]).abs()*p).sum(-1)
        naive = naive - ((d[:,:,None]-d[:,None,:]).abs()*p[:,:,None]*p[:,None,:]).sum((1,2))*.5
        torch.testing.assert_close(m.crps(d,p,truth),naive)
        torch.testing.assert_close(m.median(d,p),torch.tensor([-1.,1.]))

    def test_empty_excluded(self):
        with self.assertRaises(ValueError):
            m.mass(torch.zeros(1,3),torch.zeros(1,3,dtype=torch.bool))

    def test_complete_chain(self):
        n,t,s,k = 3,2,5,5
        torch.manual_seed(88)
        xyz = torch.rand(n,s,3)
        xyz[...,2] += .5
        old = xyz[:,None].expand(n,t,s,3) + .02
        g = torch.rand(n,t,s,k,8)
        rgb = torch.rand(n,t,s,k,3)
        valid = torch.ones(n,s,dtype=torch.bool)
        valid[0,0] = False
        edges = m.material_edges.Edges(g,rgb,rgb,rgb,valid[:,None,:,None].expand(n,t,s,k),
                                       old,xyz,torch.arange(s).repeat(s,1))
        normal = torch.zeros_like(xyz)
        normal[...,2] = 1.
        bank = m.sf.tb.Bank(None,None,None,None,None,valid,None,xyz,torch.eye(3).expand(n,3,3),
                            torch.rand(n,4,3))
        panel = m.Panel(edges,normal,torch.zeros(n,3,s,3),valid,bank)
        tr = np.array([0,2])
        plan = [(tr,None)] * m.wide.STEPS
        net, trace = m.train('hy',panel,tr,valid[tr],torch.zeros(2,2,5),plan)
        self.assertEqual(len(trace),36)
        for method in (None,net):
            p = m.forecast(panel,torch.zeros(n,s),method)
            self.assertEqual(tuple(p['support'].shape),(n,4,s))
            self.assertTrue((p['choice'][0,:,0] == -1).all())
            self.assertFalse(p['support'][0,:,0].any())
