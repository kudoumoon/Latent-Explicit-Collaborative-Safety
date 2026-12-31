import unittest
import inspect
import ast
from experiments.E4_68M_relations import relative_fit

import numpy as np

from experiments.E4_68M_relations.relative_fit import contrast, event_inverse, diagonal_blocks, train


class RelativeTest(unittest.TestCase):
    def test_seal_reserved_keys(self):
        tree = ast.parse(inspect.getsource(relative_fit.main))
        calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)
                 and getattr(node.func,'id',None)=='seal']
        self.assertEqual(len(calls),1)
        keys = {kw.arg for kw in calls[0].keywords} | set(relative_fit.PINS)
        self.assertFalse(keys & {'pin','order'})
        self.assertIn('target_order',keys)

    def test_exact_contrast_inverse(self):
        p = np.kron(np.eye(3),contrast(np.array([-1.,-2.,1.,1.,2.])))
        q = np.kron(contrast(np.zeros(3)),np.eye(5))
        m = event_inverse(3,np.array([1.,0.,1.,1.,2.]))
        np.testing.assert_allclose(m@(np.eye(15)+p+q),np.eye(15),atol=1.e-12)
        np.testing.assert_allclose(m@np.ones(15),1.)
        self.assertAlmostEqual(np.linalg.eigvalsh(m).min(),1./3)

    def test_three_independent_targets(self):
        x = np.tile(np.array([[1.,0.,0.],[0.,0.,0.],[1.,0.,0.],[-1.,0.,0.]]),(3,1,1))
        b = diagonal_blocks(np.zeros(3),x)
        d = dict(x=np.subtract.outer(np.arange(13.),np.arange(13.))**2)
        y = np.tile(np.array([[1.,0.,1.],[0.,1.,0.]]),(6,1))
        pred,coef,_,_ = train(d,['x'],np.arange(12),np.arange(12,13),y,b)
        for k in pred:
            np.testing.assert_allclose(coef[k][:,0],coef[k][:,2])
            np.testing.assert_allclose(pred[k][0,0]+pred[k][0,1],1.)
        x[0,2,0] += .01
        with self.assertRaises(ValueError):
            diagonal_blocks(np.zeros(3),x)
