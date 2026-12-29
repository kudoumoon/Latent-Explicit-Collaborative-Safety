import unittest

import numpy as np

from experiments.E4_67C10_evidence import native as n
from experiments.E4_67C10_evidence import native_geometry as g


class NativeTests(unittest.TestCase):
    def test_entry(self):
        move = np.array([0., 1.])
        pts = np.array([[0., .6, .3], [.1, .6, .4], [0., -.6, 0.],
                        [0., .205, 0.], [.195, .7, 0.], [0., 1.20, 0.]])
        result = g.first(pts, move)
        np.testing.assert_allclose(result[:2], [.405, .6-np.sqrt(.195**2-.02)])
        self.assertTrue(np.isposinf(result[2:]).all())
        rng = np.random.default_rng(11)
        points = rng.normal(size=(10000, 3))
        move = np.array([.31, -.9])
        first = g.first(points, move)
        for f in (.25, .5, .75, 1.):
            self.assertTrue(np.array_equal(first < f*np.linalg.norm(move), g.strict(points, f*move)))

    def test_alignment(self):
        pose = np.tile(np.eye(4), (29, 1, 1))
        slots = np.array([4, 8, 12])
        world = pose[slots]
        world[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        path = np.tile(np.eye(4), (1, 13, 1, 1))
        path[0, :, 2, 3] = np.linspace(0., .6, 13)
        x = dict(camera_cv=pose, request_cv=path, command_m=np.array([0., 0., .6]))
        _, move, _ = g.registered(x, slots, world)
        np.testing.assert_allclose(move, [0., .6])
        path[0, 6, 0, 3] = .3
        with self.assertRaises(ValueError):
            g.registered(x, slots, world)
        path[0, 6, 0, 3] = 0.
        world[-1, 1, 3] = .1
        with self.assertRaises(ValueError):
            g.registered(x, slots, world)

    def test_coordinates(self):
        x = np.arange(480*832).reshape(480, 832)
        v = g.four(g.tiled(x))
        self.assertEqual(v[27].tolist(), [x[40, 40], x[40, 56], x[56, 40], x[56, 56]])

    def test_trace_and_no_evidence(self):
        pose = np.tile(np.eye(4), (29, 1, 1))
        pose[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        k = np.array([[480., 0., 416.], [0., 480., 240.], [0., 0., 1.]])
        d = np.zeros((29, 480, 832), dtype=np.float32)
        d[8, 240, 416] = .5
        d[12, 232, 424] = .5
        d[-2] = d[8]+d[12]
        d[-1, 240, 416] = 1.
        d[-1, 232, 424] = .2
        result = g.physical(k, pose, d, np.array([4, 8, 12]), np.array([0., .6]))
        self.assertEqual(np.isfinite(result['first']).sum(), 2)
        self.assertEqual(np.isfinite(result['sparse']).sum(), 1)
        self.assertEqual(int(result['ever'].sum()), 2)
        self.assertEqual(int(result['latest'].sum()), 1)
        self.assertEqual(int(result['final'].sum()), 0)
        self.assertEqual(int(result['final_deeper'].sum()), 1)
        self.assertEqual(int(result['final_occluded'].sum()), 1)
        self.assertEqual(n.totals([]), {'requests': 0})
