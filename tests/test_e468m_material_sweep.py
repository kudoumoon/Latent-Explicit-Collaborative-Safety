import unittest
import numpy as np

from experiments.E4_68M_relations import material_sweep as m


class MaterialClock(unittest.TestCase):
    def setUp(self):
        self.action = np.array([[1.,0.,0.], [0.,1.,0.], [0.,0.,0.]])

    def test_coincident_space_distinct_times(self):
        p = np.zeros((1, 4, 3))
        p[0, :, 0] = .6+m.TIMES
        d, t = m.sweep(p, self.action, contact=True)
        other = m.sweep(p, self.action, sync=False)
        bounded = m.sweep(p, self.action, sync=False, within=True)
        self.assertAlmostEqual(bounded[0, 0], -.1)
        self.assertAlmostEqual(d[0, 0], .4)
        self.assertAlmostEqual(other[0, 0], -.2)
        self.assertTrue((t == -1.).all())
        self.assertTrue((other <= d+1.e-9).all())

    def test_standing_behind_vertical_edge_and_contact(self):
        p = np.broadcast_to(np.array([[.5,0.,.4],[.5,0.,.55],[0.,0.,.2]])[:,None], (3,4,3))
        d, t = m.sweep(p, self.action, contact=True)
        self.assertAlmostEqual(d[0, 0], -.1)
        self.assertAlmostEqual(t[0, 0], .5-np.sqrt(.03))
        self.assertAlmostEqual(d[1, 0], .05)
        self.assertEqual(t[1, 0], -1)
        self.assertEqual(t[2, 2], 0.)
        np.testing.assert_allclose(d, m.sweep(p, self.action, sync=False), atol=1.e-9)

    def test_material_motion_not_camera_motion(self):
        z = np.tile(np.eye(3, 4), (3, 1, 1))
        z[:, 0, 3] = -m.TIMES[1:][::-1]
        p = np.array([[0., 0., 0.]])
        old = z[None, :, :, 3].copy()
        d = m.postulates(p, old, z)
        for key in ('rigid', 'mirror', 'quarter'):
            np.testing.assert_equal(d[key][0, :, 0], m.TIMES)
        z[2, 1, 3] += .1
        with self.assertRaisesRegex(ValueError, 'transport'):
            m.postulates(p, old, z)

    def test_rotating_joint(self):
        z = np.tile(np.eye(3, 4), (3, 1, 1))
        z[0, :2,:2] = [[0.,1.], [-1.,0.]]
        point = np.array([[1., 0., 0.]])
        old = np.einsum('tij,pj->pti', z[:,:,:3], point)
        paths = m.postulates(point, old, z)
        np.testing.assert_equal(paths['rigid'][0, -1], [0., 1., 0.])
        np.testing.assert_equal(paths['mirror'][0, -1], [2., 1., 0.])
