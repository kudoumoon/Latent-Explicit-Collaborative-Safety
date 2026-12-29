"""Synthetic camera, trajectory and read-only checks. No benchmark access."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C8G_memory import v3 as g5
from experiments.E4_67C11_value import v3_adapter as v3
from wms.smb import checked, paths, single_action

UP = np.array([0., -1., 0.])
AXES = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def fixture(n=2, shape=(480, 832), steps=13):
    h, w = shape
    d = np.zeros((h, w), np.float32)
    u0, du, v0, dv = v3.GRIDS[shape]
    u, v = u0+40*du, v0+30*dv
    d[v, u] = .6
    a = np.array([0., 0., .8])
    return dict(rgb=np.broadcast_to(np.uint8(0), (n, h, w, 3)),
                K_rgb=np.array([[450., 0., u], [0., 450., v], [0., 0., 1.]]),
                t_s=np.arange(n)/24, camera_cv=np.tile(np.eye(4), (n, 1, 1)),
                depth_m=np.broadcast_to(d, (n, h, w)), valid=np.broadcast_to(d > 0, (n, h, w)),
                query_index=np.array(n-1), request_index=np.arange(steps),
                request_cv=paths(a[None], steps), command_m=a)


class V3ReplayTests(unittest.TestCase):
    def test_g5_parity_and_source(self):
        x = fixture(3, steps=2)
        x['camera_cv'][:, 2, 3] = [-.25, -.125, 0.]
        x['t_s'] = np.array([0., .17, .51])
        world = x['camera_cv'].copy()
        world[:, :3] = AXES @ world[:, :3]
        moves = np.tile([0., .8], (34, 1))
        old, results = g5.baseline(x['K_rgb'], world, x['t_s'], x['depth_m'], moves)
        log, (row,) = v3.replay(checked(x, 'main', True), up_cv=UP)
        self.assertEqual(log['state'], old['state'])
        self.assertEqual((log['last'], log['peak']), (old['last'], old['peak']))
        for field in ('decision', 'physical', 'gap', 'reason', 'required', 'missing', 'seconds'):
            self.assertEqual(row[field], results['0'][field])
        self.assertEqual(row['decision'], 'REJECT')
        self.assertEqual(row['source']['native_uv'], [421, 244])
        self.assertEqual(log['window_s'], .51)
        json.dumps([log, row], allow_nan=False)

    def test_origin_and_horizontal_heading_independent_of_terminal_camera(self):
        x = fixture(3)
        x['camera_cv'][:, 2, 3] = [-.5, -.25, 0.]
        poses, plan = v3.horizontal(x, UP)
        np.testing.assert_array_equal(poses[0, :3, :3], AXES)
        np.testing.assert_array_equal(poses[0, :3, 3], [0., 0., 1.])
        np.testing.assert_array_equal(plan[0, 0], [0., .5, 1.])
        change = np.eye(4)
        change[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        change[:3, 3] = [.25, 0., -1.]
        x['camera_cv'][:2] = change @ x['camera_cv'][:2]
        revised, _ = v3.horizontal(x, UP)
        np.testing.assert_array_equal(revised[:2], poses[:2])

    def test_nonlevel_query_requires_calibrated_up(self):
        x = fixture()
        # The optical axis is pitched 30 degrees below horizontal.
        c, s = np.cos(np.pi/6), np.sin(np.pi/6)
        up = [0., -c, -s]
        x['command_m'] = np.array([0., -.8*s, .8*c])
        x['request_cv'] = paths(x['command_m'][None], 13)
        poses, plan = v3.horizontal(x, up)
        np.testing.assert_allclose(plan[0, -1], [0., .8, 1.])
        np.testing.assert_allclose(poses[0, 2, :3], up)
        _, (bad,) = v3.replay(x, up_cv=UP)
        self.assertEqual(bad['unsupported'], 'nonhorizontal_path')
        _, (good,) = v3.replay(x, up_cv=up)
        self.assertIsNone(good['unsupported'])

    def test_prefix_bend_yaw_and_return_are_not_a_chord(self):
        x = fixture(steps=4)
        x.update(command_m=np.array([.8, 0., -.6]), prefix_m=np.array([0., 0., .6]))
        p = x['request_cv'][0]
        p[1:, :3, 3] = [[0., 0., .6], [.8, 0., .6], [.8, 0., 0.]]
        p[1, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        log, (row,) = v3.replay(x, up_cv=UP)
        self.assertEqual(row['decision'], 'REJECT')
        x['request_cv'] = paths(np.array([[.8, 0., 0.]]), 4)
        del x['prefix_m']
        x['command_m'] = np.array([.8, 0., 0.])
        same, (chord,) = v3.replay(x, up_cv=UP)
        self.assertEqual(log['state'], same['state'])
        self.assertEqual(chord['decision'], 'UNKNOWN')
        self.assertGreater(chord['missing'], 0)

    def test_current_preserves_last_motion_lattice_and_tick(self):
        x = fixture(3)
        x['camera_cv'][:, 0, 3] = [-.34, -.17, 0.]
        trace = []

        class Audit(v3.DirectedMemory):
            def update(self, obs, direction):
                trace.append((obs.camera_to_world.tolist(), direction.tolist(), obs.seconds))
                return super().update(obs, direction)

        with patch.object(v3, 'DirectedMemory', Audit):
            v3.replay(x, up_cv=UP)
            log, (row,) = v3.replay(x, up_cv=UP, current_only=True)
        self.assertEqual(len(trace), 4)
        self.assertEqual(trace[-1], trace[-2])
        self.assertEqual(trace[-1][1], [1., 0., 0.])
        self.assertEqual(log['updates'], 1)
        self.assertEqual(row['tick'], 2)
        self.assertEqual(row['source']['tick'], 2)
        self.assertAlmostEqual(row['source']['xyz'][0], .34)

    def test_dynamic_native_clock_and_single_vs_bank(self):
        x = fixture(49, (360, 624))
        for field in ('query_index', 'request_index', 'request_cv', 'command_m'):
            del x[field]
        x['actions_m'] = np.column_stack([np.linspace(-.3, .3, 34), np.zeros(34), np.full(34, .8)])
        x['actions_m'][1] = 0.
        obs = checked(x, 'counterfactual', True)
        log, rows = v3.replay(obs, up_cv=UP, protocol='counterfactual')
        self.assertEqual((log['updates'], log['window_s'], log['ttl_ticks']), (49, 1., 24))
        self.assertEqual(len(rows), 34)
        self.assertEqual(rows[1]['decision'], 'UNKNOWN')
        self.assertEqual(rows[17]['decision'], 'REJECT')
        self.assertEqual(rows[17]['source']['native_uv'], [315, 183])
        self.assertEqual(log['missing'], sum(r['missing'] for r in rows))
        self.assertEqual(log['required'], sum(r['required'] for r in rows))
        solo = single_action(obs, 17)
        archived = {k: a for k, a in solo.items() if k != 'rgb'}
        state, (row,) = v3.replay(archived, up_cv=UP, protocol='counterfactual', archived=True)
        self.assertEqual(state['state'], log['state'])
        self.assertEqual(row, rows[17])
        with self.assertRaisesRegex(ValueError, 'plan clock'):
            v3.replay(dict(solo, request_s=np.arange(121)), up_cv=UP, protocol='counterfactual')
        self.assertFalse(obs['request_cv'].flags.writeable)
        json.dumps([log, rows], allow_nan=False)

    def test_archived_input_has_no_synthetic_rgb(self):
        x = checked(fixture(), 'main', True)
        y = {k: a for k, a in x.items() if k != 'rgb'}
        self.assertEqual(v3.replay(y, up_cv=UP, archived=True), v3.replay(x, up_cv=UP))
        with self.assertRaisesRegex(ValueError, 'field boundary'):
            v3.replay(y, up_cv=UP)
        for change, error in [({'rgb': x['rgb']}, 'field boundary'),
                              ({'label': np.array(1)}, 'field boundary'),
                              ({'t_s': np.zeros(2)}, 'archive clock'),
                              ({'valid': ~x['valid']}, 'archive depth'),
                              ({'camera_cv': np.zeros((2, 4, 4))}, 'archive anchor'),
                              ({'K_rgb': np.zeros((3, 3))}, 'archive intrinsics')]:
            with self.assertRaisesRegex(ValueError, error):
                v3.replay(dict(y, **change), up_cv=UP, archived=True)

    def test_unsupported_retained_and_corruption_raises(self):
        x = fixture()
        d = np.zeros_like(x['depth_m'])
        changes = [(None, {}, 'missing_gravity'), (UP, dict(valid=d > 0, depth_m=d), 'empty_sensor')]
        c = x['camera_cv'].copy()
        c[0, 1, 3] = .01
        changes.append((UP, dict(camera_cv=c), 'variable_height'))
        for up, change, reason in changes:
            log, (row,) = v3.replay(dict(x, **change), up_cv=up)
            self.assertEqual(log['unsupported'], reason)
            self.assertEqual(row['reason'], reason)
            self.assertEqual(row['decision'], 'UNKNOWN')
            self.assertIsNone(row['missing'])
        for key in ('trial', 'label', 'status', 'group', 'future'):
            with self.assertRaisesRegex(ValueError, 'field boundary'):
                v3.replay(dict(x, **{key: np.array(1)}), up_cv=UP)
        with self.assertRaisesRegex(ValueError, 'query clock'):
            v3.replay(dict(x, query_index=np.array(0)), up_cv=UP)
        with self.assertRaisesRegex(ValueError, 'depth'):
            v3.replay(dict(x, valid=~x['valid']), up_cv=UP)
        with patch.object(v3.DirectedMemory, 'update', side_effect=ValueError('error')):
            with self.assertRaisesRegex(ValueError, 'error'):
                v3.replay(x, up_cv=UP)

    def test_no_irregular_sampling_or_truncation(self):
        x = fixture()
        d = np.ones((2, 60, 80))
        uv = np.stack(np.meshgrid(16+((np.arange(80)+.5)*15.6).astype(int), 6+12*np.arange(60)), -1)
        x.update(rgb=np.broadcast_to(np.uint8(0), (2, 720, 1280, 3)),
                 depth_m=d, valid=d > 0, depth_uv=uv)
        log, (row,) = v3.replay(x, up_cv=UP)
        self.assertEqual(log['unsupported'], 'nonuniform_depth_uv')
        self.assertIsNone(row['physical'])
        _, (row,) = v3.replay(fixture(steps=129), up_cv=UP)
        self.assertEqual(row['unsupported'], 'too_many_nodes')
        x = fixture()
        x['request_cv'][0, 5, 0, 3] = 3.1
        _, (row,) = v3.replay(x, up_cv=UP)
        self.assertEqual(row['unsupported'], 'path_over_6m')
