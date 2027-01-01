import unittest

import numpy as np

from experiments.E4_68M_relations import marginal_gap as mg


class MarginTest(unittest.TestCase):
    def test_contrasts(self):
        y = np.array([[0, 1], [0, 1]])
        m = np.array([[[2., 1.]]*4, [[1., 2.], [3., 1.]]*2])
        _, _, _, typ, binary, common = mg.contrasts(y, m)
        self.assertEqual(typ.tolist(), [1, 3])
        self.assertEqual(binary.tolist(), [0, 0])
        self.assertTrue(common.all())

    def test_donor(self):
        h = np.array([0, 0, 0])
        y = np.array([[0, 1]]*3)
        x = np.array([[[1., 0.], [0., 1.], [.75, .25], [.1, .3]]]*3)
        w = np.eye(4)[:3]
        stats = mg.swaps(h, w, x, y, mg.contrasts(y, x))['total']
        self.assertAlmostEqual(stats[1], stats[2])
        self.assertGreater(stats[2], stats[3])
        self.assertEqual(stats[4:], [3, 2, 2, 3])

    def test_scale(self):
        x = np.full((1, 4, 1), -.002)
        self.assertEqual(mg.scale_for(x, np.array([[1.]]), np.ones((1, 1))), .3)
        self.assertEqual(mg.scale_for(x, np.array([[0.]]), np.ones((1, 1))), .001)

    def test_gradient_with_fractional_relation(self):
        x = np.zeros((3, 0))
        r = np.array([[[.9], [.2], [.8], [.1]]]*3)
        q, _, _ = mg.fit(x, r, np.ones((3, 1)), np.ones((3, 1))/3, x)
        self.assertTrue((q[:, 0] > q[:, 2]).all())
