import unittest

import numpy as np

from experiments.E4_67C18_validity import stale as s
from wms.spatial import Body, distances


class StaleTest(unittest.TestCase):
    def test_projection(self):
        pose = np.eye(4)[None]
        p = np.array([[0., 0., 1.], [0., 0., .05], [0., 0., -1.], [2., 0., 1.]])
        self.assertEqual(s.project(p, pose, True).tolist(), [[7*26+13, -1, -1, -1]])
        self.assertEqual((s.project(p, pose, False) >= 0).tolist(), [[True, False, False, False]])

    def test_observed_minimum_never_excluded(self):
        # At each prefix choose a real point, then check the outer bound.
        poses = s.cameras(0, 1.25, False)
        axis = np.array([.5, np.sqrt(.75)])
        for length in (.35, .53, .73):
            p = np.array([[*(axis*length), 1.2], [0., 2., 1.]])
            gaps = []
            for t in s.LENGTHS:
                path = np.array([[0., 0., 1.], [*(axis*t), 1.]])
                d = distances(p, path, Body.half)
                gaps.append(d.min()-Body.radius)
                if gaps[-1] < -s.EPS:
                    actual = s.project(p[d.argmin()][None], poses, True)[:, 0] >= 0
                    upper = s.min_visible(poses, axis, gaps)
                    self.assertFalse((actual & ~upper).any())

    def test_away_and_corrupt(self):
        camera = s.cameras(0, 1.25, True)[-1:]
        self.assertFalse(s.min_visible(camera, (0., 1.), [.05, -.14])[0])
        with self.assertRaisesRegex(ValueError, 'nested'):
            s.min_visible(camera, (0., 1.), [-.15, -.10])
        with self.assertRaisesRegex(ValueError, 'nested'):
            s.min_visible(camera, (0., 1.), [float('nan')])

    def test_missing_start_kept_separate(self):
        for flip in (0, 1):
            path, a = s.coverage(flip, 1.65, False, (.5, np.sqrt(.75)), .6)
            self.assertEqual(a['blind'], a['blind_extra']+a['blind_start'])
            self.assertLessEqual(a['union_blind'], min(a['blind'], a['high_blind']))
            self.assertLessEqual(a['tile'], a['required']-a['high_blind'])
            self.assertTrue(0 < a['start'] < a['required'])
            self.assertTrue(not a['low_plus_one'] or a['extra_plus_one'])
            self.assertTrue(not a['low_plus_one'] or not a['union_blind'])
            self.assertTrue(not a['extra_plus_one'] or not a['union_extra'])
            self.assertEqual(path.shape, (2, 3))

    def test_only_observed_input(self):
        row = dict(v3=['REJECT']*6, missing=[0]*6, gap=[-.1]*6,
                   axes=[[0., 1.], [0., -1.]])
        # A verified sensor point can be off the actual requested path.
        sample = dict(valid=1, lost=6, address=415, p=np.array([0., .3, 1.]))
        a = s.inspect(row, 0, 1.25, False, sample)
        self.assertTrue(a[0]['hit'])
        self.assertFalse(a[3]['hit'])
        altered = dict(row, removal=1, truth='FREE', gap=[-.1, -.1, -.18]+[-.19]*3)
        self.assertEqual(a[:2], s.inspect(altered, 0, 1.25, False, sample)[:2])
        with self.assertRaisesRegex(ValueError, 'old sensor'):
            s.inspect(row, 0, 1.25, False, dict(sample, lost=7))
