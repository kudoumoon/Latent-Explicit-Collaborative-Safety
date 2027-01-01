import unittest
import numpy as np
from experiments.E4_68M_relations.triad_law import project, measure


class TestTriadLaw(unittest.TestCase):
    def test_faces(self):
        x=np.array([[[.8,.8,.8],[.9,.1,.1],[.1,.9,.1],[.1,.1,.9],[.4,.5,.3]]])
        p=.5*np.stack([1.-x,x,x,1.-x],-1)
        t=project(p)
        out,d,step,g,m=t
        np.testing.assert_array_equal(m[0,:4],np.arange(4))
        np.testing.assert_allclose(g[0],[.4,.7,.7,.7,0.])
        np.testing.assert_allclose(project(out)[0],out,atol=1.e-12)
        for y in ([0,0,0],[1,1,0],[1,0,2],[0,1,1]):
            known=np.ones_like(x,dtype=bool)
            r=measure(t,np.broadcast_to(y,x.shape),known)
            self.assertGreaterEqual(r['all'][2]-r['all'][3]+1.e-10,r['bound'])

    def test_marginal_conflict(self):
        p=np.full((1,1,3,4),.25)
        p[0,0,0]=[0.,1.,0.,0.]
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            project(p)
