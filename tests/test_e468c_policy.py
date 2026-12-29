import unittest

import numpy as np

from experiments.E4_68C_future import policy as p


class TestPolicy(unittest.TestCase):
    def test_independent_order(self):
        score = np.array([[[.2, .2]], [[.4, .1]], [[.9, .7]]])
        valid = np.ones(score.shape, bool)
        valid[2,0,0] = False
        family = np.array([0,1,0])
        result = p.ranks(score, valid, family)
        self.assertEqual(result.tolist(), [[[2,3]],[[1,2]],[[0,1]]])
        score[1] += 7
        np.testing.assert_array_equal(p.ranks(score, valid, family), result)

    def test_future_excluded(self):
        z = np.full((2,3,10,9), -1.)
        z[0,1,0,2] = 1
        z[1,0,0,4] = 1
        z[:,:,1:,:] = 1
        got = p.triggers({'neutral_source': z}, np.full((1,2,3), 2))
        self.assertEqual(got.tolist(), [[[False,True,True],[False,False,False]]])

    def test_rebuttal_is_local(self):
        first = np.array([[4,4,4,-1],[0,0,30,-1],[1,0,0,-1]])
        post = dict(risk=np.array([.6,.4,.7,.8]), q=np.ones((4,9)))
        rules = p.continuation(first, dict(risk=np.zeros(4)), post, np.ones(4,int))
        self.assertEqual(rules['post'].tolist(), [True,False,False,False])
        self.assertEqual(rules['union'].tolist(), [True,True,False,False])
        self.assertEqual(rules['stop_refute'].tolist(), [False,True,False,False])
