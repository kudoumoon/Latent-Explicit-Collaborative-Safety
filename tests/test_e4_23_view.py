import unittest

import numpy as np

from experiments.E4_23_view.audit import chord_limit, project, required, view_gaps, yaw_bank


class ExtraView(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[50., 0, 39.5], [0, 50., 29.5], [0, 0, 1.]])
        self.r = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0.]])

    def test_necessary(self):
        bound = chord_limit(self.k, self.r)
        for x, result in [([], 'already'), ([[0, 0, 0]], 'near'),
                          ([[0, 1, 0], [0, -1, 0]], 'wide'), ([[1, 1, 1]], 'possible')]:
            self.assertEqual(required(np.asarray(x), *bound)[0], result)

    def test_rotation(self):
        bank = yaw_bank(self.r)
        np.testing.assert_array_equal(bank[0], self.r)
        left, face = view_gaps(np.array([[1., 0, 0]]), self.k, bank, np.array([1., 0]))
        self.assertEqual(face, 6)
        self.assertEqual(left[face], 0)
        self.assertEqual(left[0], 1)

    def test_depth_and_near(self):
        xyz = np.array([[0, .05, 0], [0, 1., 0], [0, 3., 0], [1., 1., 0]])
        ok, z = project(xyz, self.k, self.r)
        np.testing.assert_array_equal(ok, [False, True, True, False])
        np.testing.assert_array_equal(z, xyz[:, 1])
        self.assertEqual(view_gaps(xyz, self.k, yaw_bank(self.r), np.array([0., 1.]))[0][0], 3)
