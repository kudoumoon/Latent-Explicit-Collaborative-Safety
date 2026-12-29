import unittest

import numpy as np
import torch

from experiments.E4_68G_relations.transport import (
    N, REF, _neighbors, _one_history, _project, build_transport, paired,
)


class Transport(unittest.TestCase):
    def setUp(self):
        self.grid = _neighbors(2, 8, 'cpu')
        self.h = torch.eye(16).repeat(5, 1, 3)
        self.z = torch.ones(5, 16)
        self.valid = self.z.bool()

    def test_reciprocal_local_motion_and_border(self):
        self.h[4, [0, 2, 7, 8]] = self.h[4, [2, 0, 8, 7]]
        index, weight = _one_history(self.h, self.z, self.valid, *self.grid)
        self.assertTrue((index[:4, 0, 0] == 2).all())
        self.assertEqual(index[4, 2, 0], 0)
        self.assertGreater(weight[2, 0, 0], .99)
        self.assertEqual(weight[4, 2, 0], weight[2, 0, 0])
        self.assertTrue((index[:, 7:9] == -1).all())
        self.assertTrue((weight.sum(-1) <= 1).all())
        self.assertTrue(torch.equal(weight == 0, index == -1))

    def test_missing_and_uninformative(self):
        self.valid[4, 1] = False
        self.z[4, 1] = float('nan')
        self.z[4, 2] = 100.
        self.h[0].zero_()
        index, weight = _one_history(self.h, self.z, self.valid, *self.grid)
        self.assertTrue((index[0] == -1).all())
        self.assertTrue((weight[:, 1:3] == 0).all())
        self.assertTrue(torch.isfinite(weight).all())
        with self.assertRaises(ValueError):
            build_transport(self.h, self.z, self.valid)

    def test_control_and_partial_rejection(self):
        h = torch.arange(2 * 5 * 3 * 72, dtype=torch.float32).reshape(2, 5, 3, 72).requires_grad_()
        mean, diff, mass = paired(h)
        self.assertTrue(torch.equal(mean, (h + h[:, REF]) * .5))
        self.assertTrue(torch.equal(diff, h[:, REF] - h))
        self.assertTrue((mass == 1).all())
        index = torch.full((2, 5, 3, 4), -1, dtype=torch.int32)
        weight = torch.zeros_like(index, dtype=torch.float)
        index[1, 4, 1, :2] = torch.tensor([2, 0])
        weight[1, 4, 1, :2] = torch.tensor([.5, .25])
        mean, diff, mass = paired(h, index, weight)
        self.assertTrue(torch.equal(mean[0], h[0]))
        self.assertTrue((diff[0] == 0).all())
        self.assertEqual(mass.sum(), .75)
        expected = h[1, 2, 2] * .5 + h[1, 2, 0] * .25 - h[1, 4, 1] * .75
        torch.testing.assert_close(diff[1, 4, 1], expected)
        diff.sum().backward()
        self.assertTrue((h.grad[0] == 0).all())
        self.assertTrue((h.grad[1, 2, 2] == .5).all())
        self.assertTrue((h.grad[1, 4, 1] == -.75).all())

    def test_offline_visibility_and_rejection_denominators(self):
        # Nominal frame 36 moves one block right by frame 48.
        camera = np.tile(np.eye(4), (49, 1, 1))
        link = camera.copy()
        link[48, 0, 3] = .12
        depth = np.ones((49, 12, 72))
        active = np.ones_like(depth, bool)
        valid = active.copy()
        valid[48, 6, 30] = False
        depth[48, 6, 42] = .5
        active[48, 6, 54] = False
        index = np.full((N, 4), -1, np.int32)
        weight = np.zeros((N, 4), np.float32)
        index[0, 0], weight[0, 0] = 1, .75
        # The final source projects into the padded region with no observation.
        arrays = [np.pad(a, ((0, 0), (0, 0), (0, 552))) for a in (active, depth, valid)]
        stats = _project(2, index, weight, np.diag([100., 100., 1.]), camera, link,
                         arrays[0], arrays[1], arrays[2])
        self.assertEqual(stats['moved_local']['top1'], 1)
        self.assertEqual(stats['moved_local']['true_mass'], .75)
        self.assertEqual(stats['moved_local']['rejected'], 1)
        self.assertEqual(stats['unverified']['n'], 2)
        self.assertEqual(stats['missing']['n'], 2)
        self.assertEqual(sum(r['n'] for r in stats.values()), 6)
