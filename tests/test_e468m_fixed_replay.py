import unittest

import numpy as np

from experiments.E4_68M_relations import fixed_replay as fr


class TestStationary(unittest.TestCase):
    def test_equal_triple_mass_and_derivative(self):
        rng = np.random.default_rng(12)
        x, y = rng.normal(size=(15,4)), rng.integers(0,2,15)
        z, w = rng.normal(size=5), rng.normal(size=5)
        loss, grad = fr.objective(z,x,y)
        d = 1.e-6
        near = (fr.objective(z+d*w,x,y)[0]-fr.objective(z-d*w,x,y)[0])/(2*d)
        self.assertAlmostEqual(near, w @ grad, places=6)
        self.assertGreater(loss, 0.)
        self.assertAlmostEqual(fr.objective(z,np.tile(x,(3,1)),np.tile(y,3))[0],
                               3*loss-x.shape[1]*np.square(z[1:]).sum())

    def test_zero_variance_and_partition(self):
        x = np.array([[1.,0.],[2.,0.],[1.,0.],[3.,0.]])
        z = np.array([[2.,100.],[2.,0.]])
        pred, state = fr.fit(x,np.array([0,1,0,1]),z)
        self.assertAlmostEqual(*pred)
        self.assertFalse(state['keep'][1])

    def test_leave_one_and_drift(self):
        ids = np.array([0]*3+[1]*3)
        f = np.array([[.6,.25],[.7,.7],[.8,.3],[.2,.6],[.4,.9],[.2,.8]])
        old = np.full_like(f,.2)
        code = np.tile([1,0],(6,1))
        row = fr.fixed_report(f,code,old,ids,np.zeros_like(f,bool))
        self.assertEqual(row['flips'],1)
        self.assertEqual(row['miss'],3)
        self.assertEqual(row['false'],4)
        self.assertEqual(row['net']['without_best'],0)
        self.assertEqual(row['net']['by'],[3,0])

    def test_layout_has_no_depth(self):
        rng = np.random.default_rng(42)
        x = {k:rng.normal(size=(2,4,len(v))) for k,v in fr.pf.NAMES.items()}
        a = fr.designs(x)
        x['coverage'][...,1::4] += 4.
        b = fr.designs(x)
        np.testing.assert_array_equal(a['layout'],b['layout'])
        self.assertFalse(np.array_equal(a['single'],b['single']))
        self.assertEqual(a['single'].shape,b['stable'].shape)
