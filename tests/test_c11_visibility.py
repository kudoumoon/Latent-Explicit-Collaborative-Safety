"""Synthetic checks for the C11 free-centre opportunity audit."""
import json
import unittest

import numpy as np

from experiments.E4_67C11_value import v3_adapter as v3, visibility
from wms.smb import paths, single_action
from wms.spatial import Body, Config, Observation, _frame, _target_cells


UP = [0., -1., 0.]


def fixture(n=1, action=(0., 0., .6), steps=2):
    d = np.broadcast_to(np.float32(2.), (n, 360, 624))
    a = np.array(action)
    return dict(K_rgb=np.array([[156., 0., 315.], [0., 156., 183.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (n, 1, 1)), t_s=np.arange(n)/24,
                depth_m=d, valid=d > 0, query_index=np.array(n-1),
                request_index=np.arange(steps), request_cv=paths(a[None], steps),
                command_m=a)


def check(x, up=UP, protocol='main'):
    result = visibility.limits(x, up, protocol)
    json.dumps(result, allow_nan=False)
    return result


class VisibilityTests(unittest.TestCase):
    def test_depth_near_cut_margin_and_rounding(self):
        z = np.array([.05, np.nextafter(.05, 1.), .075, .075, .0625, .0625, .5, .5, .5])
        u = [0., 1., 2., 3., 4., 5., -.5, 6.5, 6.501]
        q = np.column_stack((z*u, np.zeros(len(z)), -z))
        d = np.array([[1., 1., .05, 100., .0725, np.nextafter(.0725, 1.), 1.]])
        level, pixel, _ = visibility._project(q, np.eye(3), d)
        np.testing.assert_array_equal(level, [0, 3, 1, 1, 2, 3, 3, 3, 0])
        np.testing.assert_array_equal(pixel[-3:], [0, 6, 7])
        f32 = d.astype(np.float32)
        f32[0, 3] = np.nextafter(np.float32(.05), np.float32(1.))
        levels, _, _ = visibility._project(q, np.eye(3), f32)
        np.testing.assert_array_equal(levels[2:4], [1, 2])

    def test_age_24_inclusive_and_trace(self):
        for n in (25, 26):
            x = fixture(n, action=(0., 0., 0.))
            x['camera_cv'][0, 2, 3] = -.9
            x['t_s'] *= 2.
            y = check(x)
            start, row = y['start'], y['rows'][0]
            self.assertEqual(y['window_start'], n-25)
            self.assertEqual(row['required'], y['unique_cells'])
            self.assertEqual(row['extra']['cells'], 0)
            self.assertEqual(row['extra']['sampled']['first'], {})
            self.assertEqual(start['sampled']['clear'], start['cells'])
            if n == 25:
                self.assertEqual(start['recent'], start['sampled'])
            else:
                self.assertLess(start['recent']['seen'], start['cells'])
                missing = start['recent']['first']['never_seen']
                self.assertEqual((missing['seen_ticks'], missing['tick']), (0, 25))
                self.assertIsNone(missing['native_uv'])
                self.assertAlmostEqual(missing['time_s'], 25/12)
            item = start['sampled']['first']['clear']
            u, v = item['native_uv']
            self.assertEqual((item['tick'], item['time_s'], item['clear_ticks']), (0, 0., 1))
            self.assertEqual(((u-35) % 7, (v-3) % 6), (0, 0))
            self.assertEqual(item['depth_m'], x['depth_m'][0, v, u])

    def test_complementary_grids_and_empty_depth(self):
        x = fixture()
        d = np.zeros_like(x['depth_m'])
        d[0, 171, 315] = 2.  # sampled return, native projection v=170
        d[0, 209, 315] = 2.  # native return, sampled projection at v=207
        d[0, 170, 315] = .5
        x.update(depth_m=d, valid=d > 0)
        y = check(x)['rows'][0]['extra']
        self.assertGreater(y['union']['clear'], y['sampled']['clear'])
        self.assertGreater(y['union']['clear'], y['native']['clear'])
        self.assertEqual(y['native']['first']['no_clearance']['native_uv'], [315, 170])
        self.assertEqual(y['sampled']['first']['clear']['native_uv'], [315, 171])
        d.fill(0.)
        x['valid'] = d > 0
        y = check(x)['rows'][0]['extra']['union']
        self.assertGreater(y['seen'], 0)
        self.assertEqual(y['valid'], 0)
        self.assertEqual(y['first']['invalid_only']['depth_m'], 0.)

    def test_near_plane_witness_even_when_pitched(self):
        for pitch in (0., .75, -1.1):
            c, s = np.cos(pitch), np.sin(pitch)
            x = fixture(2, action=(0., -.6*s, .6*c))
            up = [0., -c, -s]
            x['camera_cv'][0, :3, 3] = [-.076, .074*s, -.074*c]
            y = check(x, up)
            point = y['terminal_blind']
            pose, _ = v3.horizontal(x, up)
            eye = pose[-1, :3, 3]
            xyz = np.array(point['cell'])*.15
            self.assertLess(point['z_m'], .05)
            self.assertAlmostEqual(point['z_m'], (xyz-eye) @ pose[-1, :3, 2])
            self.assertLess(np.linalg.norm(xyz[:2]-eye[:2]), .20)
            self.assertLess(abs(xyz[2]-eye[2]), .30)
            _, (last,) = v3.replay(x, up_cv=up, archived=True, current_only=True)
            self.assertGreater(last['missing'], 0)

    def test_direct_projection_and_v3_bound_for_bent_path(self):
        x = fixture(4, (.6, 0., 0.), 4)
        x['camera_cv'][:, 2, 3] = [-.71, -.54, -.33, 0.]
        x['request_cv'][0, 1:3, :3, 3] = [[0., 0., .9], [.6, 0., .9]]
        depth = np.random.default_rng(942).uniform(0., 2., x['depth_m'].shape)
        x.update(depth_m=depth, valid=depth > 0)
        y = check(x)
        poses, plan = v3.horizontal(x, UP)
        cells = _target_cells(plan[0], Body(), .15)
        self.assertGreater(len(cells), check(fixture(action=(.6, 0., 0.)))['unique_cells'])
        _, (row,) = v3.replay(x, up_cv=UP, archived=True)
        self.assertEqual(row['required'], y['rows'][0]['required'])
        for key in ('sampled', 'native'):
            k, d = x['K_rgb'], x['depth_m']
            if key == 'sampled':
                k, d = v3.reduced(k, d)
            union = np.zeros((3, len(cells)), bool)
            for t, pose in enumerate(poses):
                obs = Observation(t, x['t_s'][t], d[t], d[t] > 0, k, pose @ v3.CV_GL,
                                  1., 0., 'synthetic', True)
                _, project = _frame(obs, Config())
                seen, valid, _, gap = project(cells*.15)
                union |= np.stack([seen, valid, valid & (gap >= .01)])
            for i, name in enumerate(('seen', 'valid', 'clear')):
                count = y['start'][key][name] + y['rows'][0]['extra'][key][name]
                self.assertEqual(count, union[i].sum())
            if key == 'sampled':
                self.assertGreaterEqual(row['missing'], len(cells)-union[2].sum())

    def test_bank_deduplication_and_order(self):
        x = fixture(49, steps=121)
        del x['command_m']
        a = np.zeros((34, 3))
        a[::2, 2], a[3::2, 0] = .8, -.7
        x.update(actions_m=a, request_cv=paths(a, 121), request_s=np.linspace(0., 1., 121))
        y = check(x, protocol='counterfactual')
        self.assertEqual(y['rows'][1]['extra']['cells'], 0)
        self.assertLess(y['unique_cells'], sum(r['required'] for r in y['rows']))
        single = check(single_action(x, 3), protocol='counterfactual')
        self.assertEqual(y['start'], single['start'])
        self.assertEqual(y['rows'][3], single['rows'][0])
        order = np.arange(34)
        order[2:] = order[2:][::-1]
        changed = dict(x, actions_m=a[order], request_cv=x['request_cv'][order])
        self.assertEqual(check(changed, protocol='counterfactual'),
                         dict(y, rows=[y['rows'][i] for i in order]))

    def test_unsupported_and_corrupt_are_distinct(self):
        x = fixture(2)
        self.assertEqual(check(x, None)['unsupported'], 'missing_gravity')
        x['camera_cv'][0, 1, 3] = .002
        self.assertEqual(check(x)['rows'][0]['unsupported'], 'variable_height')
        self.assertIsNone(check(x)['start'])
        for x, reason in [(fixture(action=(0., .1, 0.)), 'nonhorizontal_path'),
                          (fixture(action=(0., 0., 6.01)), 'path_over_6m'),
                          (fixture(steps=129), 'too_many_nodes')]:
            y = check(x)
            self.assertGreater(y['start']['cells'], 0)
            self.assertEqual(y['rows'], [dict(unsupported=reason, required=None, extra=None)])
        with self.assertRaisesRegex(ValueError, 'field boundary'):
            check(dict(fixture(), status=np.array(1)))
        with self.assertRaisesRegex(ValueError, 'archive depth'):
            check(dict(fixture(), valid=~fixture()['valid']))
