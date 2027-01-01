import unittest
import numpy as np
from experiments.E4_68M_relations import direction_transfer as dt


class FrozenDeployment(unittest.TestCase):
    def test_missing_and_geometry(self):
        q = np.array([[[0.,3.],[0.,2.],[0.,1.]]])
        valid = np.array([False,True,True])
        mat = np.array([[0.,1.]])
        site, issued = dt.nominate(np.empty((3,0)),q,valid,(mat,0.))
        self.assertEqual(site[0],1)
        self.assertFalse(issued[0])

    def test_frozen_local_matches_full(self):
        rng = np.random.default_rng(268)
        x = rng.normal(size=(1560,6))
        q = rng.normal(size=(4,1560,4))
        alt = np.roll(q,1,0)
        g = rng.normal(size=(4,1560,10))
        rgbd = rng.normal(size=(1560,15))
        readers,selectors = {},{}
        u = {'rgbd':rgbd,'geometry':x[:,:0],'shifted':np.roll(x,780,axis=0),
             'broadcast':np.broadcast_to(x.mean(0),x.shape)}
        for name in dt.sd.ARMS:
            n = u.get(name,x).shape[-1]
            readers[name,0] = rng.normal(size=11+n*4),np.r_[rng.normal(size=10),.7,2.]
        for tag,n in zip(dt.TAGS,[7,1]):
            selectors[tag,0] = rng.normal(size=(n,4)),1.
        out = dt.score_one(x,np.ones(1560,bool),q,alt,g,rgbd,selectors,readers,0)
        for name in dt.sd.ARMS:
            a = u.get(name,x)
            v,c = dt.sd.map_scores(*readers[name,0],g[None],a[None],
                                   (alt if name=='pseudo' else q)[None])
            for tag in dt.TAGS:
                at = np.arange(4),out[tag+'_site']
                np.testing.assert_allclose(v[0][at],out[name+'_'+tag])
                if name in dt.MAIN:
                    np.testing.assert_allclose((v-c)[0][at],out[name+'_'+tag+'_off'])
                    vv,_ = dt.sd.map_scores(*readers[name,0],g[None],u['shifted'][None],q[None])
                    np.testing.assert_allclose(vv[0][at],out[name+'_'+tag+'_roll'])

    def test_rgbd_convention(self):
        rng = np.random.default_rng(0)
        obs = dict(z=rng.integers(0,10,(39,49,1560),dtype=np.uint8),
                   rgb=rng.integers(0,255,(39,49,1560,3),dtype=np.uint8))
        np.testing.assert_array_equal(dt.features(obs),dt.w.ap.measured(obs))
