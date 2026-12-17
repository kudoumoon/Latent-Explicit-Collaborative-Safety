import unittest

import numpy as np

from experiments.E4_17_trajectory import panel
from experiments.E4_17_trajectory.inputs import windows


class RecordedWindowsTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.broadcast_to(np.array(
            [[1., 0., 0., .1], [0., 0., 1., -.1],
             [0., -1., 0., 1.57], [0., 0., 0., 1.]]), (49, 4, 4)).copy()
        self.poses[:, 1, 3] = np.linspace(-.60, -.10, 49)
        grid = np.zeros((60, 60, 60), bool)
        grid[:, 11, :] = True
        self.origin = np.array([-1.5, -1., 0.])
        k = np.array([[40., 0., 39.5], [0., 40., 29.5], [0., 0., 1.]])
        self.frames = [panel.sensor.measure(grid, self.origin, .05, p, k) for p in self.poses[::4]]
        self.paths = panel.proposals(self.poses[-1])

    def test_measured_paths(self):
        self.assertEqual(len(windows(333)), 4)
        self.assertEqual(windows(333)[0][0], 0)
        self.assertEqual(windows(333)[-1][-1], 332)
        np.testing.assert_allclose(self.paths[:, 0], np.tile([.1, -.1, 1.57], (16, 1)))
        np.testing.assert_allclose(self.paths[0, 1], [.1, .35, 1.57])
        idx = panel.summary_index(self.frames, self.paths)
        self.assertLess(min(idx['gaps'][0]), -.001)
        seen = panel.inferred_boxes(self.frames, self.paths, self.origin, .05)
        self.assertLess(seen['gaps'][0], -.001)
        self.assertIsNone(seen['gaps'][8])

    def test_constant_z(self):
        args = self.frames, self.poses[:, :3, 3], np.arange(13)/4, self.paths
        for method in ('v1', 'v3'):
            d = panel.remember(*args, method)
            self.assertEqual(d['answers'][0]['decision'], 'REJECT')
        self.poses[2, 2, 3] += .01
        with self.assertRaisesRegex(ValueError, 'variable'):
            panel.remember(*args, 'v3')

    def test_empty_projection_and_column_equivalence(self):
        from experiments.E4_08_retrieval.index import column_index
        f = panel.shift(self.frames[0], 1.57)
        rgb = np.full((60, 80, 3), 72, dtype=np.uint8)
        np.testing.assert_array_equal(panel.column_index(f), column_index(dict(f, rgb=rgb)))
        masked = dict(f, valid=np.zeros_like(f['valid']))
        self.assertEqual(len(panel.project(masked)[0]), 0)
        self.assertTrue((panel.column_index(masked)['row'] == 255).all())

    def test_v1_reset_recorded(self):
        self.frames[-1] = dict(self.frames[-1], valid=np.zeros((60, 80), bool))
        d = panel.remember(self.frames, self.poses[:, :3, 3], np.arange(13)/4, self.paths, 'v1')
        self.assertEqual(d['resets'][0]['invalid'], 'no_valid_depth')
        self.assertTrue(all(r['decision'] == 'UNKNOWN' for r in d['answers']))
