import unittest
import numpy as np

from experiments.E4_67C14_relations.targets import foreground, displacements


class TestTargets(unittest.TestCase):
    def test_foreground(self):
        depth = np.array([[1., 1., 0.], [1.2, 1., 2.], [1.4, 1., 1.]])
        np.testing.assert_array_equal(foreground(depth), [[2, 0, -1], [1, 0, -1], [0, 0, -1]])

    def test_transport(self):
        cfg = dict(mech='curved_arc', param=0., theta0=0., v0=1., p0=[2., 0.])
        d = displacements(np.array([[1., 0.]]), np.array([-1.]), cfg, .1)
        np.testing.assert_allclose(d[0, :, 0], 1.+np.arange(5)/4)
        cfg['param'] = 1.
        d = displacements(np.array([[2., 1.]]), np.array([-.5]), cfg, 1.)
        np.testing.assert_allclose(d, 0., atol=1.e-12)
