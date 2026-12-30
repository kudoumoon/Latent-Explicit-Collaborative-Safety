from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.E4_68M_relations import signature_fit as s


class LearnSignatures(unittest.TestCase):
    def test_incompatible_actions_and_missing_labels(self):
        gap = torch.tensor([[[[-1.,1.]],[[1.,-1.]],[[1.,1.]], [[-1.,1.]]]])
        b = SimpleNamespace(gap=gap,available=torch.tensor([[[True,True]]]),
                            valid=torch.tensor([[True]]))
        y = torch.tensor([[[1],[1],[0],[-1]]])
        p = torch.tensor([[[.75,.25]]],requires_grad=True)
        loss,n,pos = s.objective(b,p,y)
        self.assertEqual((int(n),int(pos)),(2,2))
        self.assertAlmostEqual(float(loss.detach()),.3125)
        loss.backward()
        self.assertTrue(torch.equal(p.grad,torch.tensor([[[-.25,-.75]]])))
        with self.assertRaises(ValueError):
            s.objective(b,p,-torch.ones_like(y))
        q = s.score(b,torch.zeros((1,1)),p)
        self.assertAlmostEqual(float(q[0,0,0].detach()),.375)

    def test_fold_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'train_0.npz'
            np.savez(path, rows=[2],active=np.zeros((1,1560),bool),
                     labels=np.full((1,34,1560),-1,np.int8))
            meta = dict(files={path.name:s.f.sha(path)})
            out = s.fold_labels(path.parent,meta,np.array([2]),0,'cpu')
            self.assertTrue((out==-1).all())
            with self.assertRaises(ValueError):
                s.fold_labels(path.parent,meta,np.array([0]),0,'cpu')

    def test_controls_and_candidate_independence(self):
        b,n,d,k,a=2,4,6144,5,3
        old = torch.zeros((b,n,k,2),dtype=torch.long)
        active = torch.ones(b,n,k,dtype=torch.bool)
        valid = torch.ones(b,n,dtype=torch.bool)
        bank=s.tb.Bank(torch.randn(b,n,k,66),old,torch.ones_like(old,dtype=torch.bool),
                       torch.randn(b,n,k,3,3),active,valid,torch.randn(b,a,n,k),
                       torch.zeros(b,n,3),torch.zeros(b,3,3),torch.randn(b,a,3))
        train={name:s.PathWeights(name) for name in s.TRAIN}
        tokens=torch.randn(b,5,n,d)
        base=s.tb.Transport('transport')
        geo=s.tb.Transport('geometry')
        result=s.infer(bank,tokens,[0,1],base,geo,train)
        self.assertEqual(tuple(result),s.ARMS)
        changed=s.infer(bank._replace(gap=bank.gap.flip(1)),tokens,[0,1],base,geo,train)
        for arm,(mass,source,weight) in result.items():
            torch.testing.assert_close(mass.flip(1),changed[arm][0])
            if arm!='pure':
                self.assertTrue(torch.equal(source,result['signature'][1]))
            self.assertTrue(torch.allclose(weight.sum(-1),torch.ones(b,n)))
            self.assertTrue((mass>=0).all() and (mass<=1).all())
