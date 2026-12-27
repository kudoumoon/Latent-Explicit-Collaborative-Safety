import unittest
from types import SimpleNamespace

import numpy as np

from wms.spatial import Body, Config, FREE, _target_cells
from experiments.E4_67C14_relations import free as f


class TestFree(unittest.TestCase):
    def test_inverse_anchor_with_turn(self):
        camera = np.repeat(np.eye(4)[None], 2, axis=0)
        camera[0, :3, 3] = [2., 0., -3.]
        camera[0, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        axes = f.v3.basis_cv(camera, [0., -1., 0.])
        original = np.array([[.1, -.4, .3], [-.7, .2, -.5]])
        lattice = (original-camera[0, :3, 3]) @ axes.T+[0., 0., 1.]
        eye = -camera[0, :3, 3] @ axes.T+[0., 0., 1.]
        np.testing.assert_allclose(f.coordinates(lattice, eye, axes),
                                   [[.1, .3, 1.4], [-.7, -.5, .8]])

    def test_missing_and_new(self):
        paths = np.array([[[0., 0., 1.], [0., 0., 1.]], [[0., 0., 1.], [.9, 0., 1.]]])
        data = np.array([([0, 0, 7], 24, 0), ([5, 0, 7], 48, 1), ([15, 0, 7], 37, 4)], FREE)
        state = SimpleNamespace(config=Config(), tick=48, free=data)
        ref = []
        for p, n in zip(paths, [1, 2]):
            r = len(_target_cells(p, Body(), .15))
            ref.append(dict(required=r, missing=r-n))
        a = f.grid(paths, state, ref)
        np.testing.assert_array_equal(a['start'], a['member'][:, 0])
        np.testing.assert_array_equal(a['tick'][a['tick'] >= 0], [24, 48])
        ref[1]['missing'] += 1
        with self.assertRaisesRegex(ValueError, 'required and missing'):
            f.grid(paths, state, ref)

    def test_provenance(self):
        poses = np.repeat(np.eye(4)[None], 49, axis=0)
        poses[:, :3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        poses[:, 2, 3] = 1.
        k = np.array([[10., 0., 40.], [0., 10., 30.], [0., 0., 1.]])
        depth = np.full((49, 60, 80), 3.)
        depth[-1] = 1.
        a = dict(cell=np.array([[0, 10, 7], [0, 5, 7], [0, 9, 7]]),
                 tick=np.array([24, 48, -1]), pixel=np.array([2440, 2360, -1]))
        state = SimpleNamespace(config=Config())
        f.project(a, state, poses, k, depth, np.arange(49)/24.)
        np.testing.assert_array_equal(a['status'], [2, 3, -1])
        np.testing.assert_allclose(a['time'], [-1., 0., np.nan])
        a['pixel'][0] = 0
        with self.assertRaisesRegex(ValueError, 'decoded free source'):
            f.project(a, state, poses, k, depth, np.arange(49)/24.)

    def test_synchrony_and_guard(self):
        axis = np.array([[.21, .05], [.188, .21], [.189, .21], [.199-5.e-8, .21]])
        d = np.array([[0., .011], [.01, .01], [.01, .01], [0., 0.]])
        gap = np.full_like(d, -.2)
        np.testing.assert_array_equal(f.first_node(axis, d, gap), [-1, 0, -1, -1])
        gap[0, 1] = .2
        with self.assertRaisesRegex(ValueError, 'same-node bound'):
            f.first_node(axis, d, gap)

    def test_stationary_grid_vs_moving_mesh(self):
        # A vertical plane translates to x=1 at the candidate endpoint.
        tri = np.array([[[0., -1., 0.], [0., 1., 0.], [0., 0., 3.]]])
        t = f.o.T
        centres = np.column_stack((t, t*0.))
        future = centres, t*0.
        old = np.array([[-1., 0.]]), np.zeros(1)
        a = dict(cell=np.array([[1, 0, 1], [2, 0, 1]]), tick=np.array([24, -1]),
                 time=np.array([-1., np.nan]), member=np.ones((2, 2), bool),
                 xyz=np.array([[1., 0., 1.], [1., 0., 1.]]))
        gap = np.full((2, 3, 2, 121), np.inf)
        for m, p in [(0, t*0.), (2, t)]:
            gap[0, m] = np.abs(np.stack((t, t*0.))-p)-.2
        result = f.score_cells(a, np.array([[1., 0.], [0., 0.]]), [(0, tri, old, future)], gap)
        np.testing.assert_allclose(result['distance'][0, 0], np.r_[2., 1.-t], atol=1.e-14)
        np.testing.assert_array_equal(result['first'][0, :, 0], [[-1, 119], [-1, -1]])
        self.assertTrue(np.isnan(result['distance'][1]).all())
        self.assertTrue((result['first'][:, :, 1] == -1).all())

    def test_pair_and_candidate_distinction(self):
        hit = np.array([[True, False], [False, True], [False, True], [True, False]])
        np.testing.assert_array_equal(f.transition(hit), [1, 2, 2, 1])
        np.testing.assert_array_equal(f.collapse(4, [0, 0, 1, 2], hit), [3, 2, 1, 0])

    def test_synthetic_replay(self):
        from wms.smb import paths

        actions = np.zeros((34, 3))
        actions[:, 2] = np.arange(34)/20.
        actions[[1, 0]] = actions[[0, 1]]
        camera = np.tile(np.eye(4), (49, 1, 1))
        camera[:, 2, 3] = np.linspace(-1., 0., 49)
        yaw = np.linspace(.4, 0., 49)
        camera[:, 0, 0] = camera[:, 2, 2] = np.cos(yaw)
        camera[:, 0, 2] = np.sin(yaw)
        camera[:, 2, 0] = -np.sin(yaw)
        depth = np.broadcast_to(np.array(2.), (49, 360, 624))
        k = np.array([[320., 0., 312.], [0., 320., 180.], [0., 0., 1.]])
        x = dict(actions_m=actions, depth_m=depth, valid=depth > 0, camera_cv=camera,
                 K_rgb=k, t_s=np.arange(49)/24., query_index=np.array(48),
                 request_cv=paths(actions, 121), request_index=np.arange(121),
                 request_s=np.linspace(0, 1, 121))
        up = [0., -1., 0.]
        log, rows = f.v3.replay(x, up_cv=up, protocol='counterfactual', archived=True)
        order = np.arange(34)[::-1]
        sample = dict(hit=np.zeros((34, 0), bool), pixel=np.empty(0, int), tick=np.empty(0, int),
                      current=np.zeros(34, bool), actions=actions[order])
        a = f.extract(x, up, dict(v3_log=log, v3=rows), order, sample)
        self.assertEqual(a['member'].sum(), log['required'])
        self.assertEqual(a['member'][a['tick'] < 0].sum(), log['missing'])
        np.testing.assert_array_equal(a['member'][:, -2], a['start'])
        self.assertTrue((a['status'] == 0).any() and (a['status'] == 3).any())
