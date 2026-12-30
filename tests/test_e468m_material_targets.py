import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.E4_68M_relations import material_targets as mt


class TestMaterialTargets(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[10., 0., 6.], [0., 10., 6.], [0., 0., 1.]])
        self.active = np.zeros((360, 624), bool)
        self.active[6, [6, 18, 30]] = True
        self.active[7, 9] = True
        poses = np.tile(np.eye(4), (49, 1, 1))
        self.camera = poses.copy()
        self.camera[48, :3, 3] = [2., 1., 4.]
        self.camera[48, :2, :2] = [[0., -1.], [1., 0.]]
        self.link = poses.copy()
        self.link[:, :3, 3] = [1., 2., 3.]
        self.link[24, 0, 3] += .5
        self.link[36, :2, :2] = [[0., -1.], [1., 0.]]
        self.link[42, 2, 3] -= 7.
        self.local, self.rigid = mt._transforms(self.camera, self.link)

    def test_camera_height_and_body_position_in_physics_axes(self):
        body = np.zeros((49, 2))
        body[48] = [2., -4.]
        model = dict(G_habitat_to_physics=mt.G.tolist())
        mt._body(self.camera, body, model)
        for axis in range(3):
            camera = self.camera.copy()
            camera[48, axis, 3] += 2.e-5
            with self.assertRaisesRegex(ValueError, 'body centre'):
                mt._body(camera, body, model)

    def test_camera_relative_motion_and_valid_active_centres(self):
        depth = np.ones((30, 52))
        depth[0, 1] = 0.
        out = mt._centres(depth, depth > 0, self.k, self.active, self.rigid)
        self.assertEqual(np.flatnonzero(out['mask']).tolist(), [0, 2])
        self.assertEqual(out['past'].shape, (3, 1560, 3))
        self.assertEqual(out['rigid'].shape, (3, 3, 4))
        self.assertFalse(out['past'][:, ~out['mask']].any())
        np.testing.assert_allclose(out['xyz'][3], [3.6, 0., 1.])
        np.testing.assert_allclose(out['past'][0, 0], [0., -.5, 1.])
        np.testing.assert_allclose(out['past'][1, 0], [2., 0., 1.])
        np.testing.assert_allclose(out['past'][2, 0], [0., 0., -6.])
        self.camera[:48, 0, 3] += 20.
        np.testing.assert_allclose(mt._transforms(self.camera, self.link)[1], self.rigid)
        self.link[36, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'rigid poses'):
            mt._transforms(self.camera, self.link)

    def points(self):
        self.keys = [str(j) for j in range(34)]
        xy = np.array([[30, 6], [18, 6], [9, 7], [6, 6], [6, 6]])
        txy = np.column_stack(([48, 48, 48, 44, 48], xy))
        part = np.column_stack((1.-(xy[:, 1]-6)/10., (xy[:, 0]-6)/10.-1., np.full(5, 2.)))
        upper = np.full((5, 34), .1)
        ticks = np.full((5, 34, 4), -1, np.int16)
        upper[0, :3] = [0., -.0001, -.02]
        ticks[0, :3, 1] = [0, 1920, 443]
        self.bank = np.zeros((34, 3))
        self.bank[2, 0] = .5
        return dict(txy=txy, source_flags=np.array([3, 1, 2, 2, 2]), depth_m=np.ones(5),
                    candidate_keys=np.array(self.keys), part_local_m=part, at_decision_m=part,
                    motion_speed_bound_m_s=np.full(5, .3), synced_min_m=upper, synced_ticks=ticks,
                    velocity_xy_m_s=self.bank[:, :2].copy())

    def extract(self, z):
        return mt._points(z, 7, self.keys, self.bank, self.active, self.k, self.local)[0]

    def test_auxiliary_order_noncentres_bounds_and_contact(self):
        out = self.extract(self.points())
        self.assertEqual(out['tile'].tolist(), [2, 0, 0])
        self.assertEqual(out['point_row'].tolist(), [7]*3)
        for name in ('tile', 'point_row', 'first'):
            self.assertEqual(out[name].dtype, np.int64)
        self.assertEqual(out['first'][0, :4].tolist(), [0, 1920, 443, -1])
        self.assertAlmostEqual(out['lower'][0, 2], -.02-.8/3840-6.e-6)
        self.assertEqual(out['old'].shape, (3, 3, 3))
        np.testing.assert_allclose(out['p'][1], [.3, .1, 1.])
        np.testing.assert_allclose(out['old'], mt._apply(self.rigid, out['p']).transpose(1, 0, 2))
        self.assertTrue(np.all(out['old'][:, 2, 2] < 0.))

    def test_reject_dispatch_clock_geometry_and_identity_errors(self):
        for field, index, value, reason in [
                ('candidate_keys', 2, '9', 'dispatch'),
                ('synced_ticks', (0, 0, 1), 1921, 'contact'),
                ('synced_ticks', (0, 2, 1), -1, 'contact'),
                ('synced_ticks', (0, 3, 1), 200, 'contact'),
                ('part_local_m', (0, 2), 5., 'reprojection'),
                ('velocity_xy_m_s', (2, 0), -.7, 'velocity'),
                ('txy', (0, 2), 20, 'active auxiliary'),
                ('motion_speed_bound_m_s', 0, np.nan, 'material point')]:
            with self.subTest(field=field, index=index):
                z = self.points()
                z[field][index] = value
                with self.assertRaisesRegex(ValueError, reason):
                    self.extract(z)

    def test_reject_other_edition_before_opening_observations(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/'SHA256SUMS').write_bytes(b'unknown')
            with self.assertRaisesRegex(ValueError, 'training manifest'):
                mt.build(root, root/'absent.npz')
