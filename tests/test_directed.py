import unittest
import numpy as np

from scripts.memory_replay import packets
from wms.cover import LIMIT, project_body
from wms.directed import ARMS, DirectedMemory, camera, choose, pack, unpack
from wms.spatial import FREE, distances, observe
from wms.witness import directions


class DirectedTests(unittest.TestCase):
    def test_direction(self):
        rng = np.random.default_rng(1234)
        p = rng.uniform(-1., 1., (250, 3))+[0., 0., 1.]
        q = p[::-1].copy()
        delta = project_body(q)-project_body(p)
        delta[:, 2] = np.maximum(0., delta[:, 2])
        for _ in range(30):
            path = rng.normal(size=(3, 3))
            path[:, 2] = 1.
            self.assertTrue(np.all(distances(q, path, .3)-distances(p, path, .3)
                                   <= np.linalg.norm(delta, axis=1)+1e-12))
        rays = directions([1., 0., 0.])
        points = np.array([[.1, 0., 1.], [.1, 0., 1.49], [.12, 0., 1.]])
        self.assertEqual(list(choose(points, [0.,0.,1.], rays, 2, 'one')), [0,2])
        self.assertEqual(list(choose(points, [0.,0.,1.], rays, 2, 'v3')), [0,1])

    def test_empty(self):
        for codec in ('pose', 'zip'):
            origin = (0., 0., 1.)
            data = pack(np.zeros(0, FREE), origin, 0, codec, {})
            free, params = unpack(data, origin, 0, codec)
            self.assertFalse(len(free) or params)

    def test_replay(self):
        for arm in ARMS:
            m = DirectedMemory(arm)
            for packet in packets():
                obs = observe(packet['frame'], **packet['sensor'])
                self.assertEqual(camera(obs).nbytes, 128)
                event, full, kept = m._step(obs, [1., 0., 0.])
                s = m.snapshot()
                np.testing.assert_array_equal(np.sort(s.free), np.sort(kept))
                self.assertFalse(np.shares_memory(s.surface, full.surface))
                self.assertLessEqual(event['payload'], LIMIT)
                self.assertEqual(len(m._core.snapshot().free), 0)
                for k, path in packet['candidates'].items():
                    self.assertEqual(m.query(k, path), s.query(k, path))
                if packet['actual']:
                    m.commit(**packet['actual'])
