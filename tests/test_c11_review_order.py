import unittest

import numpy as np
from experiments.E4_67C11_value.review_order import replay, impacts
from experiments.E4_67C11_value.source_score import dominance


class SourceRank(unittest.TestCase):
    def test_domination(self):
        v = dict(hit=np.array([[1, 1], [0, 1], [1, 0]], dtype=bool),
                 actions=np.array([[1., 0., 0.], [0., 0., 1.], [0., 0., 0.]]),
                 inside=np.ones(2, dtype=bool), tick=np.array([20, 30]), pixel=np.array([3, 7]),
                 current=np.ones(3, dtype=bool), top=np.zeros((3, 2), dtype=bool),
                 valid=np.ones(2, dtype=bool), centre=np.ones(2, dtype=bool),
                 coarse=np.array([1, 2]), deeper=np.array([True, False]))
        self.assertEqual(dominance(v)['larger'], [1])
        o, m, _ = replay(v, dict(learned=np.array([-2., 12., .3])))
        self.assertEqual(o, dict(age=0, share=1, learned=1, tie_learned=1))
        self.assertEqual(m['age'][:, 0].sum(), 2)
        self.assertFalse(m['all'][:, 2].any())
        v['inside'][:] = False
        v['deeper'][:] = False
        v['centre'][:] = False
        order, _, _ = replay(v, {})
        self.assertEqual(order['share'], -1)

    def test_all_support(self):
        hit = np.array([[1, 1], [1, 0], [1, 0]], dtype=bool)
        top = np.array([[1, 0], [1, 0], [1, 0]], dtype=bool)
        result = impacts(hit, top, np.array([False, True, False]), np.array([True, False]))
        self.assertEqual(result.tolist(), [[True, True, False], [True, True, False], [True, True, True]])
