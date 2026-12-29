import unittest

import numpy as np

from experiments.E4_24_body.geometry import axis, cpu, profile, strict


class InteriorEvidence(unittest.TestCase):
    def test_ramp_and_stationary(self):
        p = np.array([[0., .1, 0.], [0., 0., .5], [0., 0., .3]])
        path = np.array([[-1., 0., -1.], [1., 0., 1.], [1., 0., 1.]])
        d = cpu(p, path)
        np.testing.assert_allclose(d[:, 0], [.1, .2/np.sqrt(2.), 0.], atol=1e-12)
        np.testing.assert_allclose(d[:, 1], axis(p, path)[:, 1])

    def test_vertical(self):
        point = np.array([[.12, 0., 0.]])
        path = np.array([[0., 0., -1.], [0., 0., 1.]])
        self.assertAlmostEqual(cpu(point, path)[0, 0], .12)

    def test_boundaries(self):
        self.assertFalse(strict(.189, .189))
        self.assertFalse(strict(.189-1e-9, .189))
        self.assertTrue(strict(.189-2e-9, .189))

    def test_one_segment_is_insufficient(self):
        p = np.array([[0., 0., 0.], [1., 0., 0.]])
        path = np.array([[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]])
        stats = profile(axis(p, path), cpu(p, path))
        self.assertEqual(stats['picked'], 0)
        self.assertEqual(stats['left']['main'][-2:], [1, 0])

    def test_empty_does_not_create_margin(self):
        self.assertIsNone(profile(np.empty((0, 49)), np.empty((0, 48)))['margin'])
