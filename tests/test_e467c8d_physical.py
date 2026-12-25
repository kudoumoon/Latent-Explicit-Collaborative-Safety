"""Unit fixtures. They do not enter the experiment."""
import unittest
import numpy as np

from experiments.E4_67C8D_channels.physical import bins, compress, material
from experiments.E4_67C2_local.geometry import observe


class TestPhysical(unittest.TestCase):
    def test_depth_edges(self):
        z = np.array([0., .2, .499, .5, 3.999, 4., 5.])
        x = bins(np.zeros(7, int), z, slice(None))
        self.assertEqual(x[0].tolist(), [2, 1, 0, 0, 0, 0, 0, 1, 2, 1])

    def test_beyond_not_final_bin(self):
        a = np.eye(82)[[0, 79, 80, 81]]
        self.assertEqual(compress(a).argmax(1).tolist(), [0, 7, 8, 9])

    def test_pixel_union_excludes_repeats(self):
        k = np.array([[400., 0, 416], [0, 400., 240], [0, 0, 1.]])
        poses = np.eye(4)[None]
        poses[0, 2, 3] = -1.
        moves = np.tile([.6, 0.], (34, 1))
        moves[1] = 0.
        depth = np.ones((1, 480, 832))
        truth, _ = observe(k, poses, moves, np.zeros((1, 480, 832, 3)), depth)
        truth['labels'] = np.array(['BLOCK']*34)
        out = material(dict(K=k, poses=poses, moves=moves), truth, depth)
        self.assertGreater(out['witness'].sum(), 0)
        np.testing.assert_array_equal(out['witness'], out['actions'][0])
        np.testing.assert_array_equal(out['actions'].sum(2), truth['count'])
