import unittest
import torch
from experiments.E4_68M_relations import witness_pool as p
from experiments.E4_68M_relations import quantile_draw as d


class Witness(unittest.TestCase):
    def test_sweep(self):
        torch.manual_seed(17)
        n,s = 5,7
        v = torch.rand(n,s)>.1
        b = p.tb.Bank(v,v,v,v,v,v,torch.empty(n,3,s,1),torch.rand(n,s,3)-.5,
                      torch.diag(torch.tensor([1.,1.,0.])).expand(n,-1,-1),torch.rand(n,3,3))
        args = (b,torch.randn(n,s,3),torch.rand(n,3,s,3),torch.rand(n,2,s,9))
        gaps = p.diagonal(*args)
        mat = d.evaluate(*args,v)
        self.assertTrue(torch.equal(mat.diagonal(dim1=-2,dim2=-1),
                                    (gaps<-.001)&v[:,None,:,None]))

    def test_evidence_and_gradients(self):
        x = torch.full((1,3,5,9),.1)
        x[0,0,0:4] = -.1
        x[0,1,2,0] = -.1
        group = p.represent(x,torch.tensor([[1.,-1.,2.,3.,4.]]),torch.ones((1,5),dtype=torch.bool))
        active = torch.tensor([[True,True,True,False,False]])
        labels = torch.full((1,3,5),-1)
        labels[0,0,0:2] = torch.tensor([1,0])
        y = torch.tensor([[True,False,True]])
        pos,neg = p.supervision(group,active,labels,y)
        self.assertFalse(neg[0,0,2])
        self.assertTrue(neg[0,0,3])
        self.assertEqual(int(pos.sum()),1)
        net,trace,c = p.learn(group,active,labels,y)
        self.assertEqual((c['eligible'],c['contrasts'],len(trace)),(2,1,128))
        values = p.infer(group,net)
        self.assertEqual(values['rank'][0,1,2],values['any'][0,1,2]/9)
        self.assertEqual(values['noid'][0,0,0],values['noid'][0,0,1])
        self.assertEqual(net.weight[2,0],0)
        self.assertFalse(any(z[0,2].any() for z in values.values()))

    def test_no_false_source_for_unknown(self):
        x = torch.full((2,2,3,9),-.1)
        s = p.represent(x,torch.ones(2,3),torch.ones(2,3,dtype=torch.bool))
        with self.assertRaises(ValueError):
            p.padded(s,torch.ones(2,3,dtype=torch.bool),torch.full((2,2,3),-1),
                     torch.ones(2,2,dtype=torch.bool))
