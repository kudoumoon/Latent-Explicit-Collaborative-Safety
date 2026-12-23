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


class Directory(unittest.TestCase):
    def test_capacity_and_source(self):
        from wms.spatial import SURF
        from experiments.E4_62_conflict.conflict import append, ENTRY, query
        rows = np.empty(0, ENTRY)
        obs = np.zeros(200, SURF)
        obs["p"] = [0., 0., -1.]
        obs["pixel"] = np.tile([480*i+8*j for i in range(10) for j in range(10)], 2)
        obs["t"] = np.repeat([1, 2], 100)
        camera = np.tile(np.eye(4), (4, 1, 1))
        rgb = np.zeros((4, 480, 832, 3), np.uint8)
        with self.assertRaises(ValueError):
            append(rows, obs, 2, camera[:3], rgb[:3])
        rows = append(rows, obs, 3, camera, rgb)
        self.assertEqual(rows.nbytes, 6000)
        self.assertEqual(len(rows), 150)
        choices, mask, delayed = query(rows, np.array([[0., 0., -1.], [.4, 0., -1.]]), 462)
        self.assertTrue(delayed and mask.any() and all(mask[k] for k in choices.values()))


class Transfer(unittest.TestCase):
    def test_pose_labels(self):
        from experiments.E4_62_conflict.transfer import cameras
        self.assertEqual(len(cameras()), 6)
