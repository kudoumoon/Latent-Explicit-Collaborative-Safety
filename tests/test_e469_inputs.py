"""Synthetic input contract tests only. No experiment metrics."""
import unittest

import numpy as np

from experiments.E4_69_system import compat, hycore, vthree


class NativeInputs(unittest.TestCase):
    def test_sensors(self):
        x = np.zeros((360, 624, 3), dtype=np.uint8)
        baseline = compat.sample(x)
        x[0, 0] = 255
        self.assertEqual(baseline, compat.sample(x))
        x[6, 6] = 1
        self.assertNotEqual(baseline, compat.sample(x))
        with self.assertRaises(ValueError):
            compat.sample(x[:, :-1])

    def test_encoder_identity(self):
        components = [np.zeros(3), np.eye(4), np.eye(3)]
        self.assertTrue(hycore.identical(components, components))
        self.assertFalse(hycore.identical(components, components[:2]))
        for i in range(3):
            other = [a.copy() for a in components]
            other[i].flat[0] += 1.e-12
            self.assertFalse(hycore.identical(components, other))
            other[i] = components[i].astype(np.float32)
            self.assertFalse(hycore.identical(components, other))

    def test_sweep(self):
        x = dict(action=np.array([1., 0., -1.]), basis=np.eye(3)[:, [0, 2]]*[1., -1.],
                 pose=np.broadcast_to(np.eye(4), (49, 4, 4)), k=np.eye(3))
        depth = np.broadcast_to(0., (49, 360, 624))
        data, up = vthree.calibrated(x, depth)
        np.testing.assert_array_equal(up, [0., 1., 0.])
        path = data['request_cv'][0, :, :3, 3]
        np.testing.assert_array_equal(path[[0, 12, 24]], np.arange(3)[:, None]*x['action']/2)
        self.assertFalse(data['valid'].any())
        x['action'][1] = 1.
        with self.assertRaises(ValueError):
            vthree.calibrated(x, depth)
