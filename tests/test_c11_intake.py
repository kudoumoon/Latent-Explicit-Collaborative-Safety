import unittest

import numpy as np

from experiments.E4_67C11_value.intake import calibrate, fingerprint, plane


class Intake(unittest.TestCase):
    def test_rank(self):
        self.assertIsNone(plane([[0, 0, 0], [1, 0, 0]])['up'])
        self.assertIsNone(plane(np.eye(3))['up'])
        v = np.array([[1, 0, 0], [0, 1, 1.], [1, 1, 1.]])
        np.testing.assert_allclose(plane(v)['up'], [0, -2**-.5, 2**-.5], atol=1e-14)
        self.assertEqual(plane(v), plane(v[::-1]))

    def test_no_blind_axis(self):
        x = dict(camera_cv=np.tile(np.eye(4), (2, 1, 1)),
                 request_cv=np.tile(np.eye(4), (1, 2, 1, 1)))
        x['camera_cv'][0, 0, 3] = 1.
        self.assertEqual(calibrate(x, 'main')['mode'], 'unidentified')
        old = fingerprint(x)
        x['request_cv'][0, 1, 2, 3] = 1.
        self.assertEqual(calibrate(x, 'main')['mode'], 'plan_constrained')
        self.assertNotEqual(old, fingerprint(x))

    def test_dense_ue(self):
        x = dict(camera_cv=np.tile(np.eye(4), (2, 1, 1)),
                 request_cv=np.tile(np.eye(4), (1, 2, 1, 1)))
        self.assertEqual(calibrate(x, 'main', ue=True)['up'], [0., -1., 0.])
        self.assertIsNone(calibrate(x, 'main')['up'])
