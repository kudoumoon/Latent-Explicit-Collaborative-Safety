import unittest

import numpy as np
import torch

from experiments.E4_53_segment.features import local, times
from experiments.E4_54_phase import project


class PhasePoolTests(unittest.TestCase):
    def test_old_vector_and_time_order(self):
        rng = np.random.default_rng(45)
        n, c = 17, 8
        w = rng.normal(size=(13, 2, 3, 3, n))
        w[2, 1, 0, 2] = 0.
        h = rng.normal(size=(4, n, c))
        base, bank, matrix = project.phase_pools(torch.tensor(h), w)
        np.testing.assert_allclose(base, local(times(w), h), atol=1e-12)
        x = h - h.mean(1, keepdims=True)
        np.testing.assert_allclose(matrix, x[1:].reshape(-1, c), atol=1e-12)
        for i in range(12):
            expected = w[1+i] @ x[1+i//4]
            np.testing.assert_allclose(bank[:, :, i//4, :, i%4], expected, atol=1e-12)
        self.assertEqual(bank[1, 0, 0, 2, 1].count_nonzero().item(), 0)

    def test_target_alignment(self):
        rgb = np.zeros((13, 480, 832, 3), dtype=np.uint8)
        for i in range(13):
            rgb[i, 16:32, 32:48, :] = [3*i, 2*i, i]
        colors, y = project.targets(rgb)
        n = 30*52
        for i in range(12):
            expected = np.array([3, 2, 1])*(i+1)/255.
            np.testing.assert_allclose(colors[i+1, 54], expected)
            np.testing.assert_allclose(y[(i//4)*n+54].reshape(4, 3)[i%4],
                                       expected*(1-1/n))
        np.testing.assert_allclose(y.reshape(3, n, 12).sum(1), 0., atol=1e-12)

    def test_ridge_normal_equation(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(58, 7))
        y = rng.normal(size=(58, 12))
        xx, xy = x.T @ x, x.T @ y
        w, ridge, err = project.solve(torch.tensor(xx), torch.tensor(xy))
        self.assertAlmostEqual(ridge, .01*np.sum(x*x)/7)
        augmented = np.vstack([x, np.sqrt(ridge)*np.eye(7)])
        target = np.vstack([y, np.zeros((7, 12))])
        np.testing.assert_allclose(w, np.linalg.lstsq(augmented, target, rcond=None)[0],
                                   atol=1e-12)
        self.assertLess(err, 1e-10)
        self.assertEqual(project.train_sets("fresh", {"test"}), {})
