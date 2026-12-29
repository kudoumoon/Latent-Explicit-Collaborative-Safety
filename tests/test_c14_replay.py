import unittest
import numpy as np
from experiments.E4_67C14_relations.replay import subset, apply


class TestReplay(unittest.TestCase):
    def test_offset_and_scale(self):
        w = {}
        for name, size in [('motion', 10), ('proxy', 1)]:
            prefix = 'H_-1_'+name+'_'
            w[prefix+'common'] = np.array([1., 2.])
            w[prefix+'H'] = np.array([2., 4.])
            w[prefix+'coef'] = np.ones((2, size))
            w[prefix+'centre'] = np.arange(size)
        y = apply(np.array([[3.]]), np.array([[6.]]), w)
        np.testing.assert_array_equal(y.ravel(), np.r_[2+np.arange(10), 2])

    def test_pool_reordering(self):
        r = dict(valid=np.ones((90, 144), bool), base=np.zeros((90, 34, 1)),
                 mu=np.zeros(8), varying=np.ones(8), scale=1., w=np.r_[1., 0., 1., np.zeros(7)])
        z = np.zeros((2, 144))
        z[0, 4], z[1, 3] = 7., 8.
        np.testing.assert_array_equal(subset(r, z, np.array([13, 13])), [8., 9.])
        z[0, 4] = -1.
        np.testing.assert_array_equal(subset(r, z, np.array([13, 13])), [1., 9.])
