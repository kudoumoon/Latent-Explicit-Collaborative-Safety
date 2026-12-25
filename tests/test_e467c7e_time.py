import unittest

import numpy as np

from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C7E_query.temporal import K, camera, paired, query, rays_changed, scan


class TestTemporal(unittest.TestCase):
    def test_query_matches_c2_including_mirror_and_second_command(self):
        poses = np.tile(np.eye(4), (13, 1, 1))
        poses[:, 2, 3] = 1.
        poses[[4, 8], 1, 3] = -.30
        poses[:, :3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        centered = camera(poses)
        np.testing.assert_array_equal(centered[:, 2, 3], [0., 0.])
        live = np.arange(34) != 1
        bank = np.tile([0., .65], (34, 1))
        bank[1] = 0.
        bank[6:20, 0] = np.linspace(.1, .45, 14)
        bank[20:, 0] = -bank[6:20, 0]
        dense, g = addresses(K, centered, bank)
        bins, geom = query(K, centered, bank[live])
        np.testing.assert_array_equal(bins, dense[live].reshape(33, 780, 8, 10).sum(3))
        np.testing.assert_array_equal(geom, g)
        self.assertTrue(bins[1].any())
        poses[8, 0, 3] = .05
        with self.assertRaises(ValueError):
            camera(poses)

    def test_physical_thresholds_and_stop_alignment(self):
        points = np.array([[0., .2, 0.], [.196, .5, 0.], [0., .45, 0.], [.6, 0., 0.]])
        first, second = scan(points, np.array([[0., .6], [.6, 0.]]))
        np.testing.assert_array_equal(first, [2])
        np.testing.assert_array_equal(second, [3])

    def test_farther_is_local_and_nearer_is_ambiguous(self):
        old, new = np.ones(4), np.array([1., .5, 1.5, .2])
        self.assertEqual(rays_changed(old, new, np.arange(3)),
                         dict(farther=1, nearer=1, unresolved=1))

    def test_unequal_family_counts_and_empty_strata(self):
        m = paired([(0, 2.), (0, 3.), (2, -1.), (2, 0.), (2, 5.)])
        self.assertEqual(m['macro'], .75)
        self.assertEqual(m['leave'], [.5, 1.])
        self.assertEqual(m['ties'], 1)
        self.assertIsNone(paired([(1, 0.)])['leave'])
        self.assertEqual(paired([]), {'n': 0})
