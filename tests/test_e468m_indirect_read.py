import unittest

import torch
import numpy as np

from experiments.E4_68M_relations.indirect_read import address, pool


class IndirectRead(unittest.TestCase):
    def test_opposing_paths(self):
        z = np.zeros((49,30,52))
        z[-1,14,1] = z[-1,14,-2] = .25
        k = np.array([[100.,0,311.5],[0,100.,179.5],[0,0,1]])
        p = np.repeat(np.eye(4)[None],49,axis=0)
        a = np.array([[.8,0,0],[-.8,0,0],[0,0,1],[0,0,0]])
        w = address(z,k,p,a)
        np.testing.assert_allclose(w.sum((1,2)),1.)
        self.assertTrue((w[:, :-1] == 0).all())
        self.assertEqual(w[0,-1].argmax()%52, 50)
        self.assertEqual(w[1,-1].argmax()%52, 1)
        np.testing.assert_allclose(w[::-1], address(z,k,p,a[::-1]),atol=1e-12)
        features = torch.zeros(5,1560,1,dtype=torch.float64)
        features[-1,14*52+50] = 1.
        real, wrong, scene = pool(features, torch.from_numpy(w))
        self.assertGreater(real[0,0],real[1,0])
        self.assertEqual(float(wrong.sum()),0.)
        self.assertAlmostEqual(float(scene[0]),1./7800)
