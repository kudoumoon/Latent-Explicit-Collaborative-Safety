import unittest

import numpy as np

from experiments.E4_67C12_diagnosis.life import trace, flags, targets, DirectedMemory, Observation


class TraceTest(unittest.TestCase):
    def test_overlap(self):
        x = np.arange(8)
        np.testing.assert_array_equal(x, flags(x % 2 == 1, (x & 2) > 0, x > 3))

    def test_observer(self):
        camera = np.eye(4)
        camera[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        camera[2, 3] = 1.
        path = np.repeat(camera[None, :3, 3], 2, axis=0)
        _, origin, extra = targets(camera[None], [path])
        self.assertTrue(origin.any())
        self.assertFalse(extra.any())
        k = np.array([[40., 0., 40.], [0., 40., 30.], [0., 0., 1.]])
        memory = DirectedMemory('pose')
        d = np.array([0., 1., 0.])
        for tick, z in enumerate([1., 1., 2.]):
            prev = memory.snapshot()
            if tick:
                memory.commit(str(tick), path)
            obs = Observation(tick, float(tick), np.full((60, 80), z), np.ones((60, 80), bool),
                              k, camera, 1., 0., 'test', True)
            outputs = memory._step(obs, d)
            c = trace(prev, obs, d, *outputs, memory.snapshot())[0]
            if tick == 1:
                self.assertGreater(c['f_refresh'], 0)
            if tick == 2:
                self.assertGreater(c['s_4'], 0)
