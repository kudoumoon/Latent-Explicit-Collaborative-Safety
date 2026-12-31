import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import pooling_audit as pa


class NearAxis(unittest.TestCase):
    def test_component(self):
        design = np.ones((2, 1))
        w = np.array([[.02, 0., 0.]])
        p = np.array([[.7, 1.e-9, 0.], [1.2, 0., 0.]])
        action = np.broadcast_to(np.array([1., 0., 0.]), (2, 1, 3)).copy()
        plane = np.stack([np.eye(3)]*2)
        lo = np.ones((2, 1))*.1
        args = (p, np.zeros(2), action, plane, lo, lo, np.array([[.5, .5]]))
        loss, grad, part, gap = pa.gradients(design, w, args, torch.device('cpu'))
        self.assertLess(gap[0, 0]+.2, 1.e-6)
        self.assertGreater(loss, 0.)
        self.assertNotEqual(float(part[0, 1]), 0.)
        self.assertAlmostEqual(float(grad[0, 1]), float(part[0, 1]), places=10)

    def test_saved_support_replay(self):
        point = np.array([[[.6, 0., 0.], [2., 0., 0.]]])
        action = np.array([[[1., 0., 0.]]])
        gap = pa.action_gap(point, np.zeros((1, 2)), action, np.zeros_like(point))
        np.testing.assert_allclose(gap, [[[-.2, .8]]], atol=1.e-12)
