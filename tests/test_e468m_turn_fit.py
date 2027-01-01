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

    def test_collinear_targets_and_zero_angle_gradient(self):
        import torch
        xyz = np.array([[[1.,0.,0.], [2.,0.,0.], [3.,0.,0.]]])
        v = np.array([[[0.,0.,.5], [0.,0.,.3], [0.,0.,.1]]])
        past = xyz[:, None] @ tf.matrices(v) + .7
        q, p = tf.centred_targets(xyz, past, np.ones((1,3), bool), [0])
        twist = Rotation.from_rotvec([1.,0.,0.]).as_matrix()
        aligned = q @ tf.matrices(v).swapaxes(-1,-2)
        np.testing.assert_allclose(aligned @ twist.T, np.broadcast_to(p, q.shape), atol=1.e-12)
        full, info = tf.calibrate(v, (q,p), False)
        self.assertGreater(info['trace'][0][2], .01)
        self.assertLess(info['trace'][-1][1], .001)
        np.testing.assert_allclose(tf.exp_rotation(torch.tensor(v)), tf.matrices(v), atol=1.e-12)
        fixed, spectrum = tf.compress(full, v)
        self.assertGreater(spectrum[-1], spectrum[-2])
        np.testing.assert_allclose(full@v, fixed@v, atol=1.e-10)
