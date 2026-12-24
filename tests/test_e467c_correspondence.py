import unittest

import numpy as np

from experiments.E4_67C_correspondence import geometry as geom
from experiments.E4_67C_correspondence.admit import groups, summarize


class Tests(unittest.TestCase):
    def test_project(self):
        pose = np.tile(np.eye(4), (2, 1, 1))
        x = dict(camera_cv=pose, K_rgb=np.diag([100., 100., 1.]),
                 depth_m=np.full((2, 480, 832), 2.))
        pose[1, 0, 3] = .64
        uv = np.array([[64, 32], [1, 2], [100, 12], [80, 10], [64, 64]])
        pts = np.column_stack((uv*.02, np.full(len(uv), 2.)))
        x['depth_m'][1, 12, 68] = 0
        x['depth_m'][1, 10, 48] = 1
        x['depth_m'][1, 64, 32] = 3
        dst = geom.project(x, np.eye(3), 0, 1, pts, uv)
        np.testing.assert_array_equal(dst, [27, -1, -2, -3, -4])

    def test_support(self):
        grid = np.zeros(1000, int)
        dst = np.full(len(grid), 123)
        for n, expected in [(599, -1), (600, 123)]:
            self.assertEqual(geom.mapping(grid, dst, np.arange(len(dst)) < n)[0], expected)
        self.assertEqual(geom.mapping(grid[:511], dst[:511], np.ones(511, bool))[0], -1)

    def test_position(self):
        a = np.array([0, 13])
        self.assertGreater(geom.score(a, a, np.eye(3)), 0)
        self.assertLess(geom.score(a, a[::-1], np.eye(3)), 0)
        ids = np.array([0, 1, 2])
        out, n = geom.sample_pairs(ids, ids, np.random.default_rng(453))
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(out[0], [0, 2])

    def test_sweep(self):
        points = np.repeat([[0, 0, 0], [0, .4, 0], [.2, .4, 0], [1, 1, 0]], 512, axis=0)
        c = geom.action_classes(points, np.arange(len(points))//512, np.eye(4), np.array([0., .6]))
        self.assertEqual(c[:5], ['unknown', 'sweep', 'boundary', 'far', 'unknown'])

    def test_components(self):
        rows = [dict(id=i, unit=i//2) for i in range(4)]
        calls = [dict(rgb=i, motion=1, K=0) for i in [0, 1, 1, 2]]
        self.assertEqual(len(set(groups(rows, calls))), 1)

    def test_gate(self):
        p = [[1, 3], [1, 3], 1., 1., 1., None]
        base = dict(reason='paired', group=1, use='include', action='unchecked',
                    views=[dict(all_hard=0, matches=2, eligible=1, metres=0, pairs=[p])])
        rows = [dict(base, split=s) for s in ('train', 'dev')]
        self.assertFalse(summarize(rows)['proceed'])
        p[2:5] = [0., -1., 0.]
        self.assertTrue(summarize(rows)['proceed'])
