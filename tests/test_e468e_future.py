import unittest

import numpy as np
import torch
from experiments.E4_68E_foresight import future as f


class Future(unittest.TestCase):
    def test_no_result_is_not_permission(self):
        state = np.array([[['UNKNOWN','REJECT']], [['PASS','UNKNOWN']]])
        y = f.target(state, np.array([[True],[False]]), np.zeros(state.shape), np.ones(state.shape))
        np.testing.assert_array_equal(y[0,:,:4], [[0,.5,.5,0],[.5,0,0,.5]])
        with self.assertRaises(ValueError):
            f.target(state,np.array([[False],[False]]),state=='PASS',state=='PASS')

    def test_shared_prior_across_plans(self):
        torch.manual_seed(11)
        g = torch.randn(4,28,25,dtype=torch.double)
        g[:,:,:13] = g[:,0:1,:13].clone()
        h = torch.randn(4,9,4,2,2048,dtype=torch.double)
        for arm in f.ARMS:
            model = f.Reader(arm).double()
            x,z = f.transform(h,g,f.stats(h,g),arm)
            y = model(x,z)
            mass = y[:,:,:4].sum(-1)
            torch.testing.assert_close(mass,torch.ones_like(mass))
            if arm!='direct':
                p = y[:,:,:2].sum(-1)
                torch.testing.assert_close(p,p[:,0:1].expand_as(p))
            if arm=='unsigned':
                torch.testing.assert_close(y, model(x.flip(-2),z))
            if arm=='geometry':
                self.assertEqual(int(x.count_nonzero()),0)
            f.loss(y,y.detach(),arm).backward()
            choices = f.policies({arm:y.detach().numpy()}, g.numpy())
            for p in choices.values():
                np.testing.assert_array_equal(f.live.COST[p],np.tile(f.live.BUDGETS,(4,1)))
