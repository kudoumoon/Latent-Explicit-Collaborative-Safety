import unittest
import numpy as np
from experiments.E4_67C13_applicability.historic import past, certify


class TestHistorical(unittest.TestCase):
    def test_brake(self):
        t = np.array([-2., -1., -.5, 0.])
        cfg = dict(v0=1., param=2., theta0=0., p0=[0., 0.], mech='accel_brake')
        np.testing.assert_allclose(past(cfg, t)[0][:, 0], [-.25, -.25, -.25, 0.])
        cfg['param'] = -.5
        np.testing.assert_allclose(past(cfg, t)[0][:, 0], [-2.75, -1.25, -.5625, 0.])

    def test_rotation(self):
        cfg = dict(v0=1., param=1., theta0=0., p0=[0., 0.], mech='curved_arc')
        p, a = past(cfg, np.array([-np.pi/2, 0.]))
        np.testing.assert_allclose(p, [[-1., 1.], [0., 0.]])
        self.assertEqual(a[0], -np.pi/2)

    def test_bound(self):
        q = np.array([[[0., 0.], [1., 0.]]])
        x = np.array([[1., 0., 1.], [1., 0., 1.], [1., 0., 1.51]])
        d = np.array([.198, .199, 0.])
        got = certify(x, d, q, [0], np.full((1, 2), -.1))
        np.testing.assert_array_equal(got, [[True, False, False]])
