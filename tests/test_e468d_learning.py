import unittest

import numpy as np
import torch

from experiments.E4_68D_update import train as d


class Learning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6801)
        self.x = torch.randn(6,9,4,2,2,16,dtype=torch.double)
        self.geo = torch.randn(6,3,9,12,dtype=torch.double)
        self.gap = torch.randn(6,3,9,dtype=torch.double)
        self.proof = self.gap < 0

    def test_all_variants(self):
        for arm in d.ARMS:
            m = d.Reader(arm,16).double()
            x = d.slots(self.x,arm)
            y, _ = d.teacher(self.proof.numpy(), self.gap.numpy(), np.arange(6), arm, 6801)
            u = d.loss(m,x,self.geo,~self.proof,self.proof,self.proof.any(-1),
                       torch.from_numpy(y),self.gap,torch.arange(6)%2)
            u.backward()
            self.assertTrue(torch.isfinite(u))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            out = d.replay(m,x,self.geo,self.gap)
            self.assertEqual(out['neutral_source'].shape,(6,3,10,9))
            if arm == 'unordered':
                self.assertTrue(torch.equal(m.observe(x,self.geo),m.observe(x.flip(-3),self.geo)))
            if arm == 'blind':
                self.assertTrue(torch.equal(out['neutral_q'],out['paid_neutral_q']))

    def test_local_reply_and_truncation(self):
        m = d.Reader('relation',16).double()
        a = d.replay(m,self.x,self.geo,self.gap)
        gap = self.gap.clone()
        gap[:,2,5] += 3
        b = d.replay(m,self.x,self.geo,gap)
        c = d.replay(m,self.x,self.geo[:,:2],gap[:,:2])
        for k in a:
            self.assertTrue(torch.allclose(a[k][:,:2],c[k],atol=1.e-12))
            if k.startswith('paid_'):
                diff = a[k] != b[k]
                self.assertTrue(diff[:,:,6].any())
                diff[:,:,6] = False
                self.assertFalse(diff.any())
            else:
                self.assertTrue(torch.equal(a[k],b[k]))

    def test_no_cross_fold_moments(self):
        gap = self.gap.numpy().copy()
        labels = self.proof.numpy()
        for mode in ('mean','scramble','relation'):
            a, _ = d.teacher(labels,gap,np.arange(4),mode,6801)
            gap[4:] *= -2
            b, _ = d.teacher(labels,gap,np.arange(4),mode,6801)
            np.testing.assert_array_equal(a,b)
