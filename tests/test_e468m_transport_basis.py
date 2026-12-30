import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import transport_basis as t


def demo(n=3):
    z = np.ones((n,49,30,52))
    z[:, :48] += np.linspace(.4,.01,48)[None,:,None,None]
    z[:,36,0,0] = 0.
    z[:,-1,2,5] = 0.
    cam = np.tile(np.eye(4),(n,49,1,1))
    k = np.tile([[290.,0.,312.],[0.,290.,180.],[0.,0.,1.]],(n,1,1))
    a = np.tile([[1.,0.,0.],[0.,0.,1.],[0.,0.,0.]],(n,1,1))
    return dict(z=z,valid=z>0,pose=cam,k=k,action=a)


class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = t.build(demo(), 'cpu')

    def test_visibility_is_not_identity(self):
        b = self.bank
        ids = torch.arange(1560)[None].expand(3,-1)
        self.assertTrue(torch.equal(b.address[:,:,0,0][b.valid], ids[b.valid]))
        self.assertFalse(b.visible[0,0,0,1])
        self.assertFalse(b.available[0,0,1])
        self.assertTrue(b.available[0,0,3])
        self.assertFalse(b.valid[0,109])
        self.assertTrue((b.available[0,109,1:]==0).all())

    def test_paired_embedding(self):
        h = torch.arange(12).float().reshape(1,3,4,1)
        ix = torch.tensor([3,2,1,0])[None,:,None,None].expand(1,4,2,2)
        keep = torch.ones_like(ix,dtype=torch.bool)
        keep[:,2,1,1] = False
        a = t.visual_pairs(h,ix,keep,False)
        self.assertEqual(a[0,0,1].tolist(), [8.,-5.,-1.])
        self.assertEqual(a[0,2,1,2], 0.)
        b = t.visual_pairs(h,ix,keep,True)
        self.assertEqual(b[0,0,1].tolist(),[8.,-8.,-4.])

    def test_hypothesis_support_gradient(self):
        torch.manual_seed(15)
        b = self.bank
        mask = b.valid & (torch.arange(1560)[None]%11 == 0)
        offset = b.motion[:,:,1].transpose(1,2)
        target = t.label_motion(b,mask,offset)
        h = torch.randn(3,5,1560,16)
        for arm in t.TRAINED:
            net = t.Transport(arm,channels=16)
            source, logw = net(None if arm=='geometry' else h,b)
            self.assertTrue((logw.exp()[(~b.available)&b.valid[...,None]]==0).all())
            torch.testing.assert_close(logw.exp().sum(-1),torch.ones_like(source))
            parts, count = t.loss(source,logw,b,mask,offset,target)
            self.assertTrue(torch.isfinite(parts).all())
            parts.sum().backward()
            self.assertTrue(torch.isfinite(net.score[0].weight.grad).all())
            if arm != 'geometry':
                self.assertGreater(net.project[0].weight.grad.norm(),0.)
            out = t.outputs(source,logw,b)
            for k in ('moving','collapsed'):
                self.assertTrue((out[k] <= 1.e-6).all())
                self.assertTrue((out[k][:,:,109] == -1.e4).all())

    def test_single_hypothesis_collapse(self):
        b = self.bank
        w = torch.full(b.available.shape,-torch.inf)
        w[:,:,0] = 0.
        out = t.outputs(torch.zeros_like(w[:,:,0]), w, b)
        torch.testing.assert_close(out['moving'],out['collapsed'])
        self.assertFalse(out['motion'].any())

    def test_equivalent_paths_and_missing_observations(self):
        b = self.bank
        x = torch.zeros_like(b.available).float()
        motion = b.motion.clone()
        motion[:,:,:4] = 0.
        b = b._replace(motion=motion)
        w = t.normalize(x,b)
        torch.testing.assert_close(w[0,6].exp(),torch.tensor([.125,.125,.125,.125,.5]))
        out = t.outputs(x[:,:,0],w,b)
        self.assertEqual(out['weights'][0,109].sum(),0.)
        ix = torch.zeros(1,2,1,2,dtype=torch.long)
        h = torch.zeros((1,3,2,3))
        h[:,0,0] = torch.nan
        val = t.visual_pairs(h,ix,torch.zeros_like(ix,dtype=torch.bool),False)
        self.assertTrue(torch.isfinite(val).all())
        addr, ok, inside, err = t.queries(np.array([[[[-3.,2.,1.]]]]),
                np.eye(3)[None],np.ones((1,1560)))
        self.assertFalse(ok.item() or inside.item())

    def test_unchanged_sites_have_no_contrast(self):
        b = self.bank
        b = b._replace(gap=b.gap[...,:1].expand_as(b.gap))
        src = torch.zeros_like(b.valid).float()
        mask = b.valid & (torch.arange(1560)[None] % 4 == 0)
        w = t.normalize(torch.zeros_like(b.gap[:,0]), b)
        parts, count = t.loss(src,w,b,mask,b.motion[:,:,0].transpose(1,2),
                              torch.sigmoid(-b.gap[...,0]/t.RADIUS))
        self.assertEqual(count.item(),0)
        self.assertEqual(parts[-1].item(),0.)
        self.assertTrue(torch.isfinite(parts).all())

    def test_fit_and_paired_interventions(self):
        from experiments.E4_68M_relations import transport_fit as fit
        torch.manual_seed(6)
        b = self.bank
        tr = np.arange(3)
        h = torch.randn(3,5,1560,16)
        mask = b.valid & (torch.arange(1560)[None]%11 == 0)
        offset = b.motion[:,:,1].transpose(1,2)
        target = t.label_motion(b,mask,offset)
        net, trace = fit.train(t.Transport('transport',channels=16),b,h,tr,
                               (mask,offset,target),[(tr,None)])
        self.assertEqual(len(trace[0]),4)
        z = fit.predict(net,b,h,tr)
        self.assertEqual(set(z),{'transport','collapsed','uniform','static','redirect'})
        labels = np.arange(9).reshape(3,3)%4
        laws, preds = fit.infer(z,z,labels,torch.zeros(3,3))
        for name, row in preds.items():
            self.assertTrue(torch.equal(row['source'],z['transport']['source']))
            self.assertTrue(all(torch.isfinite(x).all() for x in row.values()))
            torch.testing.assert_close(row['weights'].sum(-1),b.valid.float())
        self.assertFalse(z['static']['motion'].any())
        self.assertTrue(torch.equal(preds['transport']['risk'],preds['transport']['fixed_law_risk']))
        self.assertTrue(torch.equal(z['transport']['motion'],z['collapsed']['motion']))
