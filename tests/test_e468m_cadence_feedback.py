import unittest
import numpy as np

from experiments.E4_68M_relations import cadence_feedback as cf


class Cadence(unittest.TestCase):
    def test_last_only_and_no_extra(self):
        gaps = np.ones((3, 13))
        gaps[0, -1] = -.1
        gaps[1, 6] = -.1
        gaps[2, 2] = -.02
        gaps[2, 4] = -.04
        v = cf.windows(gaps)
        self.assertEqual(v['all'].sum(1).tolist(), [1, 1, 2])
        self.assertEqual(v['inside'].sum(1).tolist(), [0, 1, 2])
        self.assertEqual(v['three'].sum(1).tolist(), [0, 1, 0])
        self.assertEqual(v['unused'].sum(1).tolist(), [0, 0, 2])
        self.assertEqual(v['deepest'].sum(1).tolist(), [0, 0, 1])
        self.assertTrue(v['deepest'][2, 4])
        self.assertTrue(v['fixed25'][2, 11])
        self.assertFalse(v['fixed25'][:2].any())

    def test_endpoint_order(self):
        p = np.array([[[1., 2., 3.], [2., 2., 3.], [3., 2., 3.]]])
        grid = cf.interpolate(p)
        np.testing.assert_allclose(grid[0, [0, 12], 0], [0., 4.])
        np.testing.assert_array_equal(grid[:, cf.PROBES], p)
        p[0, 1, 1] = .25
        with self.assertRaises(ValueError):
            cf.interpolate(p)
