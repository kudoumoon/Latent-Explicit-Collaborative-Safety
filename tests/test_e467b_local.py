import unittest

import numpy as np
import torch

from experiments.E4_67B_local.geometry import distances, windows, locate
from experiments.E4_67B_local.patch import select, replace


class Local(unittest.TestCase):
    def test_sweep(self):
        p = np.array([[0.,.6,.30],[.1,.3,.4],[0.,1.5,-.7],[0.,-.1,0]])
        d, = distances(*p.T, [(0.,1.)])
        np.testing.assert_allclose(d,[0.,.02,.41,.01],atol=1.e-10)

    def test_layout(self):
        z = np.ones((480,832), dtype=int)
        w = windows(z)
        self.assertEqual(w.shape, (14,25))
        self.assertTrue((w == 4096).all())

    def test_replacement(self):
        z = torch.zeros((1,32,8,30,52),dtype=torch.bfloat16)
        v = z.clone()
        v[:,:,1,:4,:4] = 2
        v[:,:,1,:4,6:10] = 1
        info = select([z,v],dict(slot=1,target=[0,0],controls=[[0,3],[0,6]],
                                  background=[0,6],status='ready'))
        self.assertEqual(info['off'], [0,3])
        t,x = replace(z,v,info,'target')
        o,y = replace(z,v,info,'transport')
        self.assertEqual(x,y)
        self.assertTrue(torch.equal(t[:,:,1,:4,:4],o[:,:,1,:4,6:10]))
        self.assertEqual(torch.count_nonzero(z).item(),0)
        self.assertEqual(torch.count_nonzero(t).item(),32*4*4)
        self.assertTrue(torch.equal(replace(z,v,info,'self')[0],z))
        with self.assertRaises(ValueError):
            select([z,v],dict(slot=4,target=[0,0],status='no_off'))

    def test_geometry_eligibility(self):
        a = np.zeros((3,3,14,25), dtype=int)
        b = a.copy()
        self.assertEqual(locate(a,b,None,None)['status'],'no_target')
        a[0,0,4,4] = 6
        a[1,0,2,2] = 11
        b[1,1,2,2] = 1
        chosen = locate(a,b,None,None)
        self.assertEqual(chosen['target'],[4,4])
        self.assertEqual(chosen['status'],'no_off')


class SourceActions(unittest.TestCase):
    def test_lengths_and_left_right(self):
        from experiments.E4_67B_local.score import validate_actions
        theta = np.radians(52.84)
        x, y = np.sin(theta), np.cos(theta)
        xy = np.array([[0.,1.],[0.,0.],[.8851*x,.8851*y],[-.8851*x,.8851*y],[x,y],[-x,y]])
        moves = np.insert(xy, 1, 0., axis=1)
        truth = {}
        obs = []
        for side, label in enumerate(('BLOCK','FREE')):
            obs.append(dict(command=moves[0],truth=label,id='test',arm=side))
            for key,(dx,dy) in zip((0,1,13,27),xy[:4]):
                truth['test',side,key] = dict(right_m=dx,forward_m=dy,label=label if key==0 else 'FREE')
        self.assertEqual(validate_actions(truth,obs,moves)[0][0],'BLOCK')
        wrong = moves.copy()
        wrong[2:4] = .7873*moves[4:]
        with self.assertRaises(ValueError):
            validate_actions(truth,obs,wrong)
        with self.assertRaises(ValueError):
            validate_actions(truth,obs,moves[[0,1,3,2,4,5]])
