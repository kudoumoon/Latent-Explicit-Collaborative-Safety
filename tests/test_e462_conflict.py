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

    def test_routes_and_restore(self):
        from types import SimpleNamespace
        from experiments.E4_62_conflict.capture import routes, capture33
        a = routes(np.eye(2))
        np.testing.assert_array_equal(a[1, :, 2], [0., .4, .6])
        np.testing.assert_array_equal(a[0, :, 3], [.4, .6, .8])
        marker = object()
        native = SimpleNamespace(sequence_parallel_attention_vision=marker)
        with self.assertRaises(ValueError):
            with capture33(native):
                raise ValueError("interrupt")
        self.assertIs(native.sequence_parallel_attention_vision, marker)
