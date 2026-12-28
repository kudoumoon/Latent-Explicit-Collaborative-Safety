import unittest
import numpy as np

from experiments.E4_67C26_update import serve


class ServingRules(unittest.TestCase):
    def test_alternative_requests(self):
        a = np.array([0., .5, .6, .1])
        b = np.array([.9, .2, .8, 0.])
        v = serve.trigger(a, b)
        self.assertEqual(v['union'].tolist(), [True,True,True,False])
        z = serve.pick(np.column_stack((a,b)),np.array([1,0,1,0]))
        self.assertEqual(z.tolist(), [.9,.5,.8,.1])

    def test_boundary(self):
        result = serve.tie_stats(np.array([4,5,4,4]), np.array([1,1,0,0],bool),2)
        self.assertEqual((result['low'],result['high']),(1,2))
        self.assertAlmostEqual(result['expected'],4/3)
