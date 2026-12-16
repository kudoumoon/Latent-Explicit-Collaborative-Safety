import unittest

import numpy as np

from scripts.memory_replay import packets
from wms.band import BandMemory, anchor, encode
from wms.cover import ARMS, CoverMemory, farthest, missing_count, project_body, LIMIT
from wms.spatial import FREE, distances, observe


class CoverTests(unittest.TestCase):
    def test_metric(self):
        self.assertAlmostEqual(project_body([[0, 0, 2]])[0, 2], .7)
        rng = np.random.default_rng(123)
        points = rng.uniform(-1, 1, (200, 3)) + [0, 0, 1]
        phi = project_body(points)
        ids = farthest(phi, 0, 60)
        bound = np.linalg.norm(phi[:, None]-phi[ids], axis=2).min(axis=1).max()
        for _ in range(50):
            path = rng.normal(size=(4, 3))
            path[:, 2] = 1.
            d = distances(points, path, .30)
            np.testing.assert_allclose(d, distances(phi, path-[0., 0., 1.]))
            self.assertLessEqual(d[ids].min()-d.min(), bound+1e-12)
        self.assertEqual(len(set(farthest(np.zeros((5, 3)), 3, 4))), 4)

    def test_presence(self):
        eye = (-2.6, 1., 1.)
        grid = np.indices((41, 41, 7)).reshape(3, -1).T + anchor(eye)
        free = np.zeros(len(grid[1::3]), FREE)
        free['cell'] = grid[1::3]
        data = encode(free, eye, 0, 'band')
        needed = np.vstack([grid, grid[0]-[1, 0, 0], grid[-1]+[0, 0, 1]])
        self.assertEqual(missing_count(data, eye, needed), len(needed)-len(free))
        self.assertEqual(missing_count(data, eye, grid[1::3]), 0)

    def test_replay(self):
        for arm in ARMS:
            mem = CoverMemory(arm)
            base = BandMemory(96)
            for packet in packets():
                obs = observe(packet['frame'], **packet['sensor'])
                before = mem.snapshot().digest()
                with self.assertRaises(ValueError):
                    mem.update(obs, [0., 0., 0.])
                self.assertEqual(before, mem.snapshot().digest())
                event, full = mem._step(obs, [1., 0., 0.])
                s = mem.snapshot()
                self.assertLessEqual(event['payload'], LIMIT)
                self.assertFalse(np.shares_memory(s.surface, full.surface))
                self.assertFalse(len(mem._core.snapshot().free))
                if arm == 'v2':
                    base.update(obs, [1., 0., 0.])
                    np.testing.assert_array_equal(s.surface, base.snapshot().surface)
                    self.assertEqual(mem._data, base._data)
                for k, path in packet['candidates'].items():
                    self.assertEqual(mem.query(k, path), s.query(k, path))
                if packet['actual']:
                    mem.commit(**packet['actual'])
                    if arm == 'v2':
                        base.commit(**packet['actual'])
