"""Structural E4.16 checks on independent fixtures, never the development panel."""
import json
import unittest

import numpy as np

from experiments.E4_16_timing import scene


class TimingSceneTest(unittest.TestCase):
    def test_camera_and_depth(self):
        seed = 8719
        meta = scene.generate(seed, '0010')
        frames = scene.render(json.loads(json.dumps(meta)))
        empty = scene.render(scene.generate(seed, 'empty'))
        self.assertEqual(len(frames), 13)
        self.assertEqual(set(frames[0]), {'K', 'camera_to_world', 'depth', 'valid', 'rgb'})
        for i, frame in enumerate(frames):
            pose, k, depth = frame['camera_to_world'], frame['K'], frame['depth']
            np.testing.assert_allclose(pose[:3, 3], [.075, -1.2+i*.1, 1.], atol=1.e-15)
            np.testing.assert_array_equal(-pose[:3, 2], [0., 1., 0.])
            np.testing.assert_allclose(k[:2, 2], [39.5, 29.5])
            self.assertEqual(depth.shape, (60, 80))
            self.assertTrue(frame['valid'].all())
            v, u = np.nonzero(depth < empty[i]['depth'])
            if i in (0, 6):
                self.assertTrue(len(u))
            if len(u):
                self.assertTrue((u < 40).all())
                d = depth[v, u]
                pts = np.array([(u-k[0, 2])*d/k[0, 0], d, (k[1, 2]-v)*d/k[1, 1]]).T+pose[:3, 3]
                lo, hi = np.array(meta['solids'][i]).reshape(2, 3)
                distance = np.maximum(lo-pts, pts-hi).max(axis=1)
                np.testing.assert_allclose(distance, 0., atol=1.e-14)
        for key in frames[-1]:
            self.assertEqual(frames[-1][key].tobytes(), empty[-1][key].tobytes())

    def test_history_and_blind_stop(self):
        seed = 8720
        a, b, c = (scene.generate(seed, w) for w in ('1000', '1010', '1011'))
        self.assertEqual(a['solids'][0], b['solids'][0])
        self.assertEqual(a['solids'][-1], b['solids'][-1])
        self.assertNotEqual(a['solids'][6], b['solids'][6])
        visible = [scene.render(m) for m in (a, b, c)]
        self.assertFalse(np.array_equal(visible[0][6]['depth'], visible[1][6]['depth']))
        for fast, stop in zip(visible[1], visible[2]):
            for key in fast:
                self.assertEqual(fast[key].tobytes(), stop[key].tobytes())
        self.assertTrue(all(g > .001 for g in scene.truth(c, scene.paths()).values()))
        self.assertLess(scene.truth(b, scene.paths())['right_early'], -.001)

    def test_timed_contact_and_outdated_cells(self):
        paths = scene.paths()
        self.assertEqual(set(paths), {'left_early', 'right_early', 'left_late', 'right_late'})
        originals = {cid: p.copy() for cid, p in paths.items()}
        for side, bit, cell_x, sign in [('left', '0', -.30, -1), ('right', '1', .45, 1)]:
            early, late = paths[side+'_early'], paths[side+'_late']
            np.testing.assert_array_equal(early, late[::-1])
            np.testing.assert_allclose(early[:, 0], .075+sign*np.array([0., .18, 0., 0., 0.]))
            for speed, when, tick in [('0', 'late', 3), ('1', 'early', 1)]:
                for contact in ('0', '1'):
                    meta = scene.generate(8730, bit+contact+speed+'0')
                    gaps = scene.truth(meta, paths)
                    cid = side+'_'+when
                    self.assertAlmostEqual(gaps[cid], 0. if contact == '1' else -.03, places=12)
                    self.assertTrue(all(g > .001 for k, g in gaps.items() if k != cid))
                    lo, hi = np.array(meta['solids'][-1]).reshape(2, 3)
                    cell = np.array([cell_x, 0., 1.05])
                    self.assertFalse(((lo < cell) & (cell < hi)).all())
                    shift = np.array([0., tick/6*meta['velocity_y'], 0.])
                    inside = ((lo+shift < cell) & (cell < hi+shift)).all()
                    self.assertEqual(inside, contact == '0')
        for cid, p in paths.items():
            np.testing.assert_array_equal(p, originals[cid])
        self.assertTrue(all(g > .001 for g in scene.truth(scene.generate(8730, 'empty'), paths).values()))

    def test_bad_origins_or_prefix(self):
        meta = scene.generate(8740, '0000')
        with self.assertRaisesRegex(ValueError, 'candidate'):
            scene.truth(meta, {'bad': np.zeros((5, 3))})
        meta['poses'][0][1] = -2.
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            scene.truth(meta, scene.paths())
