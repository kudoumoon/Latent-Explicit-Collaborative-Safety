import unittest
import numpy as np
import torch
from experiments.E4_68A_relation import sensors


class Sensors(unittest.TestCase):
    def test_order(self):
        x = np.random.default_rng(1).integers(0, 256, size=(13, 480, 832, 3), dtype=np.uint8)
        ids = np.array([[26*2+3, 389]])
        z = sensors.patches(x, ids)
        np.testing.assert_equal(z[0, 0, 1, 1, 0], x[8, 64:80, 112:128].ravel())
        np.testing.assert_equal(z[0, 1, 3, 0, 1], x[4, -16:, -16:].ravel())

    def test_controls(self):
        x = torch.arange(336*2).reshape(336, 1, 1, 2, 1, 1)
        late = sensors.source(None, x, None, 'late')
        self.assertTrue(torch.equal(late[:, :, :, 0], x[:, :, :, 1]))
        self.assertTrue(torch.equal(late[:, :, :, 1], x[:, :, :, 1]))
        swap = sensors.source(None, x, None, 'wrong')
        self.assertTrue(torch.equal(swap[1::2], x[::2]))
        self.assertTrue(torch.equal(swap[::2], x[1::2]))
