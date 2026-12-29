import unittest
import numpy as np

from experiments.E4_67C13_applicability.oracle import T, pose, rotate, one_actor, continuous


class ActorTest(unittest.TestCase):
    def test_between_samples(self):
        a = np.array([[1., 0.], [0., 0.]])
        xyz = np.array([[.5+1./240., 0., 1.], [0., .2, .6]])
        exact = continuous(xyz, a)
        self.assertAlmostEqual(exact[0], -.2)
        self.assertAlmostEqual(exact[1], np.hypot(.2, .1)-.2)
        diff = abs(xyz[0, 0]-T).min()-.2-exact[0]
        self.assertGreater(diff, 1.e-5)
        self.assertAlmostEqual(diff, 1./240.)

    def test_turn_and_velocity(self):
        conf = dict(mech='curved_arc', param=2., v0=1., theta0=np.pi/2, p0=[1., 0.])
        pos, hd, bound = pose(conf, 'scheduled', .25)
        np.testing.assert_allclose(pos[-1], [.5+.5*np.cos(2), .5*np.sin(2)])
        np.testing.assert_allclose(hd, 2*T+np.pi/2)
        self.assertAlmostEqual(bound, 1.5)
        q = np.array([[1., 0.], [0., 3.]])
        np.testing.assert_allclose(rotate(rotate(q, 1.), -1.), q, atol=1e-12)
        conf.update(mech='reversal_patrol', param=np.pi)
        self.assertAlmostEqual(pose(conf, 'scheduled', 0.)[0][-1, 1], 0.)

    def test_stop_and_collision(self):
        cfg = dict(mech='accel_brake', param=-2., v0=1., theta0=np.pi, p0=[.7, 0.])
        g, width, _, _ = one_actor(None, dict(kind='humanoid', radius=.28), cfg,
                                   np.zeros((1, 2)), [], np.empty((0, 3)))
        self.assertAlmostEqual(g[2, 0, -1], -.03)
        self.assertAlmostEqual(width[2, 0], 1./240.)
        self.assertTrue((g[0] > 0.).all())
        self.assertTrue((g[2, 0, 60:] == g[2, 0, 60]).all())
