import unittest
import numpy as np


class Observation(unittest.TestCase):
    def test_binding(self):
        from experiments.E4_62_conflict.prepare import identity
        rgb = np.zeros((13, 480, 832, 3), dtype=np.uint8)
        pose = np.tile(np.eye(4), (13, 1, 1))
        axes = np.eye(2)
        key = identity(rgb, pose, axes)
        for x in (rgb, pose, axes):
            x.flat[-1] += 1
            self.assertNotEqual(key, identity(rgb, pose, axes))
            x.flat[-1] -= 1
