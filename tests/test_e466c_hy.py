import unittest
import numpy as np
from experiments.E4_66C_hy.calibration import calibrate, path_cv


class Calibration(unittest.TestCase):
    def test_ue(self):
        k, edge, px = calibrate([[640,0,639.5],[0,640,359.5],[0,0,1]],1280,720)
        self.assertAlmostEqual(px[0,2],416.5)
        self.assertAlmostEqual(edge[0,2],-10.)
        self.assertAlmostEqual(k[0,2],.5)
        self.assertAlmostEqual(k[0,0],426.5/832)

    def test_time_and_axes(self):
        for n in (13,29,45):
            p = np.tile(np.eye(4),(n,1,1))
            p[0,:3,3] = [-1,0,2]
            x = path_cv(p,np.arange(n)/24)
            self.assertEqual(len(x),1+(n-1)//4)
            np.testing.assert_allclose(x[-1,:3,3],[.4,0,-.8])
            with self.assertRaises(ValueError):
                path_cv(p,np.arange(n)/12)

    def test_uniform_prefix_attention(self):
        import torch
        from experiments.E4_66C_hy.tap import mass
        q = torch.zeros(2,16,1560,128,dtype=torch.bfloat16)
        x = dict(q=q,k=q,v=torch.ones_like(q),attention=torch.ones(2,1560,2048),
                 k_txt=q[0,:,:40],v_txt=torch.ones_like(q[0,:,:40]),
                 input=q[0].view(1560,2048),hidden=q[0].view(1560,2048),
                 post_attention=q[0].view(1560,2048))
        self.assertLess(max(mass(x,1,'cpu')),1e-10)
        self.assertEqual(tuple(x['mass'].shape),(2,16,1,5,2))
        np.testing.assert_allclose(x['mass'][...,0].numpy(),40/1600)
