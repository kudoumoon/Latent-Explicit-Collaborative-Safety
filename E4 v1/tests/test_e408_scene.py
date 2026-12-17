"""Off-panel scene and synthetic distance fixtures for the retrieval screen."""
import json
import unittest

import numpy as np

from experiments.E4_08_retrieval import scene


class RetrievalSceneTests(unittest.TestCase):
    def test_independent_paths_and_worlds(self):
        routes = scene.paths()
        self.assertEqual(len(routes), 6)
        for side, x in [('L', -.96), ('R', .96)]:
            for j in range(3):
                p = routes[side+str(j)]
                np.testing.assert_array_equal(p[0], [0., 0., 1.])
                np.testing.assert_array_equal(p[-1], [x, 0., 1.])
                if j:
                    np.testing.assert_array_equal(p[1], [x/2, .18 if j == 1 else -.18, 1.])
        worlds = {w: scene.generate(111, w) for w in scene.WORLDS}
        json.dumps(worlds, allow_nan=False)
        for w, m in worlds.items():
            self.assertEqual(m['poses'], worlds['empty']['poses'])
            self.assertEqual(m['pitch'], worlds['empty']['pitch'])
            self.assertEqual(m['poses'][-1], [0., 0., 90.])
            self.assertLessEqual(max(map(abs, m['pitch'])), 15.)
            gaps = scene.truth(m, routes)
            if w in ('contact', 'empty'):
                np.testing.assert_allclose(list(gaps.values()), 0. if w == 'contact' else .02, atol=1e-12)
        solids = {w: set(map(tuple, m['solids'])) for w, m in worlds.items()}
        self.assertEqual(solids['near'] | solids['far'], solids['both'])
        self.assertEqual(solids['near'] & solids['far'], solids['empty'])
        self.assertEqual(len(solids['both']), 6)
        for cid, new in scene.paths().items():
            np.testing.assert_array_equal(routes[cid], new)

    def test_sensor_and_pairing(self):
        baseline = scene.render(scene.generate(111, 'empty'))
        for w in scene.WORLDS[1:]:
            m = scene.generate(111, w)
            frames = scene.render(m)
            self.assertEqual(len(frames), 13)
            for f, (x, y, yaw) in zip(frames, m['poses']):
                self.assertEqual(set(f), {'depth', 'valid', 'K', 'camera_to_world', 'rgb'})
                self.assertEqual(f['depth'].shape, (60, 80))
                np.testing.assert_array_equal(f['K'][:2, 2], [40., 29.])
                np.testing.assert_array_equal(f['camera_to_world'][:3, 3], [x, y, 1.])
                gaze = -f['camera_to_world'][:2, 2]
                self.assertAlmostEqual(np.rad2deg(np.arctan2(gaze[1], gaze[0])), yaw, places=4)
            for key in frames[-1]:
                np.testing.assert_array_equal(frames[-1][key], baseline[-1][key])
            self.assertTrue(any(not np.array_equal(f['depth'], g['depth'])
                                for f, g in zip(frames, baseline)))

    def test_interior_clearance_and_collision(self):
        routes = scene.paths()
        m = scene.generate(111, 'empty')
        m['solids'] = [[.47711, .12, 0., .47719, .15, .54]]
        self.assertAlmostEqual(scene.truth(m, routes)['R0'], 0., places=12)
        m['solids'].append([-.05, -.56, 0., .05, -.4, 2.])
        with self.assertRaisesRegex(ValueError, 'obstructed'):
            scene.truth(m, routes)
