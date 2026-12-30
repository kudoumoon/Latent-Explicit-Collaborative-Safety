import unittest
import numpy as np
from experiments.E4_68M_relations.quantile_score import mixing


class TestScore(unittest.TestCase):
    def test_median_is_not_a_coupling(self):
        b = np.zeros((2,9,9),bool)
        b[0,4,4] = True
        b[1] = np.eye(9,dtype=bool)
        v = mixing(b)
        np.testing.assert_allclose(v['rank'],[1/9,1])
        np.testing.assert_allclose(v['reverse'],[1/9,1/9])
        np.testing.assert_allclose(v['high'],[1/9,1])
        self.assertTrue((v['median']==1).all())

    def test_original_and_new(self):
        b = np.random.default_rng(6801).random((100,9,9))>.7
        v = mixing(b)
        np.testing.assert_array_equal(v['old']+v['fresh'],v['rank'])
        self.assertTrue((v['old']<=v['median']).all())
        self.assertFalse((v['fresh']*v['median']).any())
