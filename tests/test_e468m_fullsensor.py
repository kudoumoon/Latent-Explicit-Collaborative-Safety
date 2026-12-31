import tempfile
import unittest

import numpy as np

from experiments.E4_68M_relations import fullsensor as fs


class FullDepthTest(unittest.TestCase):
    def test_reprojection(self):
        with tempfile.TemporaryDirectory() as d:
            run = fs.build(d)
            a = np.array([[0,0,0], [0,0,1], [1,0,0], [0,0,-1.]])
            p = np.repeat(np.eye(4)[None], 3, axis=0)
            k = np.array([[100.,0,6], [0,100.,6], [0,0,1]])
            z = np.zeros((3, 12, 12))
            z[0, 6, 6] = .6
            z[1, 6, 5] = .6
            p[1, 2, 3] = -1.3
            z[2, 6, 6] = .1
            count, sub, idx = fs.sweep(run, z, k, p, a)
            np.testing.assert_array_equal(count, [[0,1,0,0],[0,0,0,1],[1,1,1,1]])
            np.testing.assert_array_equal(sub[1], [0]*4)
            self.assertEqual(idx[1, 3], 77)
            np.testing.assert_array_equal(idx < 0, count == 0)
            p[:, 1, 3] = .50
            self.assertFalse(fs.sweep(run, z, k, p, a)[0].any())

    def test_against_numpy(self):
        rng = np.random.default_rng(68024)
        z = rng.uniform(0., 2., (3, 25, 38))
        z[:, :4] = 0.
        k = np.array([[30.,0,19], [0,31.,12], [0,0,1]])
        p = np.repeat(np.eye(4)[None], 3, axis=0)
        p[1, :3, :3] = [[0,0,1],[0,1,0],[-1,0,0]]
        p[2,:3,3] = [-.1,.4,-.3]
        actions = rng.normal(size=(34,3))
        actions[:,1] = 0.
        y,x = np.indices(z.shape[1:])
        rays = np.stack([x,y,np.ones_like(x)], -1) @ np.linalg.inv(k).T
        xyz = np.einsum('tij,thwj->thwi', p[:,:3,:3], z[...,None]*rays)+p[:,None,None,:3,3]
        with tempfile.TemporaryDirectory() as folder:
            count, sub, _ = fs.sweep(fs.build(folder), z, k, p, actions)
        for i, a in enumerate(actions):
            r = xyz - np.clip((xyz @ a)/(a@a),0,1)[...,None]*a
            r[...,1] -= np.clip(r[...,1],-.3,.3)
            hit = (z>0) & (np.linalg.norm(r,axis=-1)<.199)
            np.testing.assert_array_equal(count[:,i], hit.sum((1,2)))
            np.testing.assert_array_equal(sub[:,i], hit[:,6::12,6::12].sum((1,2)))
