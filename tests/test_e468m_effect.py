import unittest

import numpy as np
import torch

from experiments.E4_68G_relations.surface import View
from experiments.E4_68M_relations import effect_fit as m


class Effects(unittest.TestCase):
    def test_tied_wrong_source_peak_hides_change(self):
        y = torch.tensor([[[1.,0.]],[[0.,1.]],[[1.,0.]]])
        z = y.flip(-1)
        self.assertEqual(tuple(m.objectives(z,y,'peak')),(0.,0.))
        level,change = m.objectives(z,y,'effect')
        self.assertEqual(level,1.)
        self.assertGreater(change,1.)
        p = torch.full_like(y,.5,requires_grad=True)
        sum(m.objectives(p,y,'effect')).backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_exact_root_and_approach(self):
        a = torch.tensor([[[1.,0.,0.],[0.,0.,0.]]])
        x = torch.tensor([[[0.,0.,0.],[.25,0.,0.],[.50,0.,0.],[0.,.1,0.],[1.,0.,1.]]])
        plane = torch.diag(torch.tensor([1.,1.,0.]))[None]
        for shift in (0.,.017):
            motion = torch.full((1,3,5,3),shift,requires_grad=True)
            gap = m.moving_gap(x,motion,plane,a)
            self.assertTrue(torch.equal(gap,m.mm.clearance(x,motion,plane,a)))
            gap.sum().backward()
            self.assertTrue(torch.isfinite(motion.grad).all())

    def test_source_only_and_fold(self):
        torch.manual_seed(43)
        b,t,n = 6,5,13
        obs = torch.randn(b,t,n,16)
        index = torch.arange(n)[None,None,:,None].expand(b,t,-1,1)
        x = (obs,index,torch.ones_like(index).float())
        bank = torch.randn(b,t,n,8)
        xyz = torch.randn(b,t,n,3)
        xyz[:,:,-1] = 0.
        valid = torch.ones((b,t,n),dtype=torch.bool)
        valid[:,:,-1] = False
        plane = torch.diag(torch.tensor([1.,1.,0.])).repeat(b,1,1)
        a = torch.eye(3).repeat(b,1,1)@plane
        measured = View(xyz,valid,plane,a,torch.zeros(b,3))
        ids = np.arange(3)
        bank[3:] = torch.nan
        mask = torch.zeros((3,n),dtype=torch.bool)
        mask[:,:3] = True
        move = torch.zeros((3,3,n,3))
        move[:,:,3:] = torch.nan
        q = m.reference(measured.subset(ids),valid[ids,-1],mask,move)
        self.assertFalse(q[:,:,3:].any())
        for arm in ('effect','peak','nochange','geometry'):
            net = m.mm.Material('geometry' if arm=='geometry' else 'material',channels=8)
            net,trace = m.train(net,x,bank,measured,ids,(mask,q),[(ids,None)],arm)
            self.assertEqual(len(trace[0]),len(m.TRACE))
            self.assertTrue(np.isfinite(trace).all())
