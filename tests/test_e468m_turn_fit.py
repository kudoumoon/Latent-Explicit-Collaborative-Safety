import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.E4_68M_relations import turn_fit as tf


class CalibratedTurn(unittest.TestCase):
    def test_planar_old_to_now(self):
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        vec = np.array([[.2,.3,.5], [.4, -.2, .3], [0.,0.,0.]])
        old = xyz @ tf.matrices(vec) + np.ones((3, 1, 3))
        old[:, 3] += 9.
        weights = np.broadcast_to([.5,.2,.3,0.], (3,4))
        v, ratio = tf.rotation_vector(xyz, old-xyz, weights)
        np.testing.assert_allclose(v, vec, atol=1.e-11)
        self.assertGreater(ratio, .1)

    def test_line_indeterminate(self):
        p = np.arange(12.).reshape(4,3)
        with self.assertRaisesRegex(Exception, 'ambiguous rotation'):
            tf.rotation_vector(p, np.zeros((3,4,3)), np.ones((3,4)))

    def test_calibration_axis_equivariance(self):
        rng = np.random.default_rng(55)
        x = rng.normal(size=(13,3,3))
        y = x[:, :1]*np.array([1.,.5,.25])[None,:,None]
        basis = Rotation.from_rotvec([.1,.2,.3]).as_matrix()
        full, diagonal, fixed = tf.calibrate(x, y)
        np.testing.assert_allclose(full, tf.calibrate(x@basis, y@basis)[0], atol=1.e-12)
        np.testing.assert_allclose(full, fixed, atol=1.e-12)
        self.assertLess(np.linalg.norm(full@x-y), np.linalg.norm(diagonal@x-y))
        self.assertEqual(np.linalg.matrix_rank(fixed), 1)
