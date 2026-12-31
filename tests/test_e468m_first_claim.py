import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.E4_68M_relations import first_claim as fc, claim_fit as fit


class Claims(unittest.TestCase):
    def test_conditional_supervision(self):
        chosen = torch.tensor([[0, 1, 2, -1, 3, 0]])
        local = torch.full((1, 6, 4), -1)
        local[0, 0, 0], local[0, 1, 1] = 1, 0
        members = torch.tensor([[True, True, True, False]])
        codes = torch.tensor([[2, 2, 2, 2, 2, 0]])
        labels = fc.targets(chosen, local, members, codes)
        self.assertEqual(labels.tolist(), [[1, 2, -1, 2, 2, 0]])
        logits = torch.tensor([[[.4, .2, .4]]]).log().repeat(len(fc.MODES), 6, 1)
        a = fc.losses(logits, labels[0])
        b = fc.losses(logits, torch.tensor([2, 2, -1, 2, 2, 0]))
        self.assertGreater(a[0], b[0])
        self.assertEqual(a[-1], b[-1])
        self.assertAlmostEqual(a[-1].item(), -np.log(.6**5*.4)/6, places=6)

    def test_geometry(self):
        torch.manual_seed(37)
        xyz, move = torch.rand(6, 3), torch.rand(6, 9, 3, 3)
        action = torch.rand(6, 3)
        plane = torch.diag(torch.tensor([1., 0., 1.])).expand(6, -1, -1)
        result = fc.segment_gaps(xyz, move, plane, action)
        ref = fc.mm.clearance(xyz[:, None].expand(-1,9,-1), move.transpose(1, 2), plane, action[:, None])
        torch.testing.assert_close(result.amin(-1), ref[:, 0])
        point = torch.tensor([[[6., 6., 1.], [-3., 0., 1.], [6., 6., -1.], [18., 6., 1.]]])
        z = torch.zeros(1, 1560)
        z[0, 0] = 1.
        addr, valid, data = fc.observed(point, torch.eye(3)[None], z)
        self.assertEqual(addr.tolist(), [[0, 0, 0, 1]])
        self.assertEqual(valid.tolist(), [[True, False, False, False]])
        self.assertEqual(data[0, :, 0].tolist(), [1., 0., 0., 1.])

    def test_simulated_nomination(self):
        torch.manual_seed(31)
        b, s, a = 3, 6, 4
        bank = SimpleNamespace(xyz=torch.rand(b, s, 3),
                               plane=torch.eye(3)[None].expand(b,-1,-1),
                               action=torch.rand(b, a, 3))
        bank.batch = lambda rows: SimpleNamespace(xyz=bank.xyz[rows], plane=bank.plane[rows], action=bank.action[rows])
        base = torch.rand(b, 3, s, 3)
        n = torch.rand(b, s, 3)
        q = torch.rand(b, 2, s, 9)
        g = fit.pool.diagonal(bank, n, base, q)
        support = torch.rand(b, a, s)
        support[:, -1] = 0.
        support[:, 0] = .5
        tokens = torch.randn(b, 5, 1560, 3, 2)
        pick, x = fc.examples(bank, base, n, q, g, torch.randn(b, s), support,
                              tokens, torch.eye(3)[None].expand(b,-1,-1),
                              torch.ones(b, 49, 1560), 'hy')
        self.assertEqual(pick[:, 0].tolist(), [0]*b)
        self.assertEqual(pick[:, -1].tolist(), [-1]*b)
        self.assertEqual(x.shape, (6,b,a,9,fc.DIM))
        self.assertFalse(x[:, :, -1].any())
        self.assertTrue(torch.equal(x[3], x[5]))
        self.assertTrue(torch.equal(x[2,...,:-6], x[3,...,:-6]))
        self.assertFalse(torch.equal(x[3], x[4]))

    def test_training_and_blank(self):
        torch.manual_seed(10)
        x = torch.randn(6, 2, 5, 9, fc.DIM)
        x[:, :, -1] = 0.
        pick = torch.tensor([[0,0,1,1,-1]]*2)
        member = torch.tensor([[True,False]]*2)
        c = torch.tensor([[2,0,2,3,0]]*2)
        local = torch.full((2,5,2),-1)
        local[:,0,0] = 1
        model, trace, counts = fc.learn(x, pick, local, member, c, 12)
        self.assertEqual(counts, {'-1':0, '0':4, '1':2, '2':2})
        self.assertTrue(np.isfinite(trace).all())
        record = {k+'_'+v:np.empty((2,5,3),np.float32)
                  for k in fc.MODES for v in ('prob','blank')}
        record['pick'] = np.empty((2,5), np.int64)
        fit.forecast(model, x, pick, np.arange(2), record)
        for name in fc.MODES:
            self.assertFalse(record[name+'_blank'][...,1].any())
            self.assertFalse(record[name+'_prob'][:,-1,1].any())
            np.testing.assert_allclose(record[name+'_prob'].sum(-1), 1., atol=1.e-6)
