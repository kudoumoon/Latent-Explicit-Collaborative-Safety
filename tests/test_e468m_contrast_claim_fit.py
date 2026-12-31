import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import contrast_claim_fit as cc


class Contra(unittest.TestCase):
    def example(self):
        a = np.array([[0.,0.,1.], [0.,0.,0.], [1.,0.,0.], [-1.,0.,0.], [0.,1.,0.]])
        act = np.broadcast_to(a,(6,5,3))
        code = np.asarray([[2,0,2,0,1], [0,0,0,2,1], [0,0,0,0,3],
                           [2,0,2,0,1], [2,0,0,2,1], [0,0,0,0,3]])
        result, n = cc.groups(np.arange(6),act,code,'cpu')
        return result,n,code

    def test_counts_and_signs(self):
        roster, n, code = self.example()
        self.assertEqual(n['history']['n'],6)
        self.assertEqual(n['action']['n'],4)
        self.assertEqual(n['history']['minority_positive'],5)
        target = code[code%2==0]
        for s, a, b in roster.values():
            for t in a,b:
                np.testing.assert_array_equal(target[t.numpy()][:,0],(s.numpy()>0)*2)
                self.assertTrue((target[t.numpy()][:,1:]==(s.numpy()[:,None]<0)*2).all())
        self.assertEqual(n['history']['unaltered'],1)

    def test_relative_likelihood_invariance(self):
        roster, _, _ = self.example()
        scores = torch.randn(6,24,dtype=torch.float64)
        for batch in roster.values():
            a = cc.auxiliary(scores,batch)
            b = cc.auxiliary(scores+3.,batch)
            torch.testing.assert_close(a[0],b[0])
            torch.testing.assert_close(a[1],b[1])
            self.assertFalse(torch.equal(a[2],b[2]))

    def test_unchanged_replay_and_gradient_independence(self):
        torch.manual_seed(9)
        roster, _, code = self.example()
        logits = torch.randn(6,24,3,requires_grad=True)
        target = torch.tensor(code[code%2==0])
        target[0] = -1
        v = cc.loss(logits,target,roster)
        ref = cc.fc.losses(logits,target)
        torch.testing.assert_close(v[0],ref[0],rtol=0,atol=0)
        v[1].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(logits.grad[1].abs().sum()>0)
        self.assertTrue(logits.grad[0].abs().sum()==0)
        self.assertTrue(logits.grad[2:].abs().sum()==0)

    def test_partial_event_blocked(self):
        with self.assertRaisesRegex(ValueError,'whole triples'):
            cc.groups(np.array([0,1,5]),None,None,'cpu')
