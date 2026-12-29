import unittest
import torch
from experiments.E4_68E_foresight import learn as e


class TestE1(unittest.TestCase):
    def test_uncovered_and_residual(self):
        proof = torch.zeros(2,3,9,dtype=torch.bool)
        proof[0,1:,3:5] = True
        permit = torch.tensor([[True,True,False],[True,True,True]])
        y = e.target(proof, permit, False)
        self.assertEqual(y[0,0,4].tolist(),[1.,0.,.5])
        self.assertEqual(y[0,1,4].tolist(),[1.,0.,0.])
        self.assertEqual(y[0,0,1].tolist(),[0.,1.,0.])
        self.assertEqual(y[1].sum().item(),0)
        self.assertTrue(torch.equal(e.target(proof,permit,True).roll(-4,2),y))

    def test_slot_order_and_future(self):
        x = torch.randn(2,9,4,2,2,2048,dtype=torch.double)
        g = torch.randn(2,3,9,12,dtype=torch.double)
        for arm in e.ARMS:
            m = e.Reader(arm).double()
            pred = e.forecast(m,x,g)
            self.assertEqual('forecast' in pred,arm!='noaux')
            if arm in ('geometry','unsigned'):
                self.assertTrue(torch.equal(pred['risk'],pred['reverse']))
            g2 = g.clone()
            g2[:,2] += 12.
            torch.testing.assert_close(e.forecast(m,x,g2)['risk'][:,:2],pred['risk'][:,:2])
            proof = torch.zeros(2,3,9,dtype=torch.bool)
            proof[0,1:,4] = True
            loss = e.objective(m,x,g,torch.zeros_like(proof),proof,proof.any(-1),
                               torch.ones(2,3,dtype=torch.bool),torch.tensor([1,1]))
            loss.sum().backward()
            self.assertTrue(torch.isfinite(loss).all())
