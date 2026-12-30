import unittest
import numpy as np
import torch

from experiments.E4_68M_relations import curve_fit as run


class Fitting(unittest.TestCase):
    def test_complete_triples(self):
        torch.manual_seed(69)
        b, n, a = 9, 3, 34
        cmd = np.zeros((b,a,3))
        cmd[:,2:,0] = np.repeat(np.arange(1,17),2)*np.tile([.1,-.1],16)
        gap = np.linspace(-.1,.5,b*a).reshape(b,a,1)
        targets = run.grid.prepare(np.concatenate((gap,gap+.0001),-1), cmd)
        x = (torch.randn(b, 5, n, 16),
             torch.arange(n, dtype=torch.int32)[None,None,:,None].expand(b,5,-1,4),
             torch.full((b,5,n,4), .25), torch.randn(b,n,3),
             torch.tensor(cmd).float(), torch.ones(b,n,dtype=torch.bool))
        h = torch.randn(b,5,n,6)
        order = np.roll(np.arange(b),3)
        net, trace = run.train(run.Curve('curve', channels=6), x, h, np.arange(b),
                               targets, [(order, None)])
        self.assertTrue(np.isfinite(trace).all())
        pred = run.predict(net, x, h, np.arange(b))
        self.assertEqual(tuple(pred['support'].shape), (9,34,3))
        with self.assertRaises(ValueError):
            run.train(net, x, h, np.arange(b), targets, [(np.roll(order,1), None)])

    def test_monotone(self):
        small = torch.tensor([.03, .07, -.05, -.08]).view(-1,1)
        law = run.calibrate(small, np.arange(4)[:,None])
        score = run.readout(-small[...,None]/.2, torch.zeros_like(small), law)
        self.assertGreater(float(score['risk'][2]), float(score['risk'][0]))
        self.assertTrue((score['risk'] >= .5-1.e-6).all())
