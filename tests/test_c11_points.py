"""Synthetic C11 native-point checks. No dataset or original observations."""
import json
import unittest

import numpy as np

from experiments.E4_67C11_value import points
from wms.smb import paths, single_action
from wms.spatial import distances


UP = [0., -1., 0.]


def sample(depth, move=(0., 0., 1.), steps=2):
    n, h, w = depth.shape
    action = np.array(move)
    return dict(K_rgb=np.array([[200., 0., w//2], [0., 200., h//2], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (n, 1, 1)), t_s=np.arange(n)/24,
                depth_m=depth, valid=depth > 0, query_index=np.array(n-1),
                request_index=np.arange(steps), request_cv=paths(action[None], steps),
                command_m=action)


def one(x):
    row, = points.audit(x, UP, 'main')
    json.dumps(row, allow_nan=False)
    return row


class NativeTests(unittest.TestCase):
    def test_bent_return_and_chord(self):
        d = np.zeros((2, 7, 7))
        d[:, 3, 3] = .6
        x = sample(d, (.8, 0., -.6), 5)
        x['prefix_m'] = np.array([0., 0., .6])
        x['request_cv'][0, 1:, :3, 3] = [[0., 0., .6], [0., 0., .6], [.8, 0., .6], [.8, 0., 0.]]
        row = one(x)
        self.assertEqual((row['current'], row['history'], row['states']['support']), (1, 1, 1))
        self.assertEqual(row['first']['support']['xyz'], [0., .6, 1.])
        self.assertEqual(one(sample(d, (.8, 0., 0.)))['current'], 0)
        self.assertEqual(one(sample(d, (0., 0., 0.)))['history'], 0)

    def test_strict_radius_start_and_cap(self):
        d = np.zeros((1, 201, 201))
        d[0, 100, 138:140] = 1.  # .190 m and exactly .195 m
        d[0, 196, 100] = 1.  # inside the cap
        d[0, 200, 100] = 1.  # outside it
        d[0, 100, 100] = .205
        self.assertEqual(one(sample(d))['current'], 2)
        d[0, 100, 100] = .206
        self.assertEqual(one(sample(d))['current'], 3)

    def test_revisit_states(self):
        for last, expected in ((.49, 'support'), (.499, 'lost_sweep'), (.45, 'occluded'),
                               (.6, 'ambiguous'), (.8, 'deeper'), (0., 'incomplete')):
            with self.subTest(expected=expected):
                d = np.zeros((2, 5, 5))
                d[0, 2, 2] = .49
                d[1] = last
                row = one(sample(d, (0., 0., .30)))
                self.assertEqual(row['history'], 1)
                self.assertEqual(row['states'][expected], 1)
                self.assertEqual(row['first'][expected]['tick'], 0)
                self.assertEqual(row['first'][expected]['native_uv'], [2, 2])
        d[1] = .8
        d[1, 1, 1] = 0.
        self.assertEqual(one(sample(d))['states']['incomplete'], 1)
        d[1, 1, 1] = .49
        self.assertEqual(one(sample(d))['states']['ambiguous'], 1)
        x = sample(d, (0., 0., -.6))
        x['camera_cv'][0, 2, 3] = -.8
        self.assertEqual(one(x)['states']['outside'], 1)

    def test_sparse_native_not_a_dense_camera(self):
        u = 16 + ((np.arange(80)+.5)*15.6).astype(int)
        v = np.arange(60)*12+6
        d = np.zeros((2, 60, 80))
        d[0, 30, 40] = .6
        d[-1] = 2.
        x = sample(d)
        x['depth_uv'] = np.stack(np.meshgrid(u, v), -1)
        x['K_rgb'][:2, 2] = [u[40], v[30]]
        row = one(x)
        self.assertIsNone(row['grid_history'])
        self.assertEqual(row['first']['incomplete']['native_uv'], [u[40], v[30]])
        self.assertEqual(row['states']['deeper'], 0)
        d[1, 30, 40] = .6
        self.assertEqual(one(x)['states']['support'], 1)
        x['camera_cv'][0, 0, 3] = .006
        self.assertEqual(one(x)['states']['incomplete'], 1)

    def test_grid_is_sampled_before_retention(self):
        for h, w, u, v in ((480, 832, 421, 244), (720, 1280, 648, 366)):
            d = np.zeros((2, h, w), dtype=np.float32)
            d[:, v, u:u+2] = .6
            x = sample(d)
            row = one(x)
            self.assertEqual((row['history'], row['current']), (2, 2))
            self.assertEqual((row['grid_history'], row['grid_current']), (1, 1))
            self.assertEqual(row['first']['grid_current']['native_uv'], [u, v])
            self.assertEqual(row['first']['grid_history']['state'], 'support')

    def test_cf_single_bank_order_and_clock(self):
        d = np.zeros((360, 624), dtype=np.float32)
        d[183, 315] = .6
        x = sample(np.broadcast_to(d, (49, *d.shape)), steps=121)
        del x['command_m']
        a = np.column_stack((np.linspace(-.4, .4, 34), np.zeros(34), np.full(34, .8)))
        a[1] = 0
        x.update(actions_m=a, request_cv=paths(a, 121), request_s=np.linspace(0., 1., 121))
        rows = points.audit(x, UP, 'counterfactual')
        self.assertEqual(rows[17]['history'], 48)
        self.assertEqual(rows[17]['grid_history'], 48)
        self.assertEqual(rows[1]['history'], 0)
        self.assertEqual(rows[0]['history'], 0)
        solo = single_action(x, 17)
        self.assertEqual(points.audit(solo, UP, 'counterfactual'), [rows[17]])
        order = np.arange(34)
        order[2:] = order[2:][::-1]
        y = dict(x, actions_m=a[order], request_cv=x['request_cv'][order])
        self.assertEqual(points.audit(y, UP, 'counterfactual'), [rows[i] for i in order])
        with self.assertRaisesRegex(ValueError, 'plan clock'):
            points.audit(dict(x, request_s=x['request_s']+1), UP, 'counterfactual')

    def test_against_independent_no_cull_sweep(self):
        r = np.random.default_rng(2041)
        depth = r.uniform(.01, 2., (5, 15, 19))
        x = sample(depth, steps=8)
        x['camera_cv'][:-1, :3, 3] = r.normal(0, .3, (4, 3))
        x['K_rgb'][0, 0] = x['K_rgb'][1, 1] = 15.
        x['request_cv'][0, 1:-1, 0, 3] = r.normal(0., .3, 6)
        # Use the original query CV system rotated to [x, z, -y], with
        # no filtering by sensor frustum, eye distance or candidate bounds.
        action = x['request_cv'][0, :, :3, 3][:, [0, 2, 1]]
        v, u = np.indices(depth.shape[1:])
        rays = np.stack(((u-9)/15., (v-7)/15., np.ones_like(u)), axis=-1)
        counts = []
        for frame, pose in zip(depth, x['camera_cv']):
            xyz = ((rays*frame[..., None]) @ pose[:3, :3].T + pose[:3, 3]).reshape(-1, 3)
            p = xyz[:, [0, 2, 1]] * [1, 1, -1]
            hit = (distances(p, action, .30) < .195) & (distances(p, np.zeros((2, 3)), .30) > .205)
            counts.append(int(hit.sum()))
        row = one(x)
        self.assertGreater(row['history'], 0)
        self.assertEqual((row['history'], row['current']), (sum(counts[:-1]), counts[-1]))

    def test_unsupported_differs_from_missing_or_invalid(self):
        x = sample(np.zeros((2, 3, 3)))
        self.assertEqual(one(x)['history'], 0)
        self.assertEqual(points.audit(x, None, 'main')[0]['unsupported'], 'missing_gravity')
        x['request_cv'][0, -1, 1, 3] = x['command_m'][1] = .1
        row = one(x)
        self.assertEqual(row['unsupported'], 'nonhorizontal_path')
        self.assertIsNone(row['current'])
        with self.assertRaisesRegex(ValueError, 'field boundary'):
            one(dict(x, label=np.array(1)))
        with self.assertRaisesRegex(ValueError, 'depth'):
            one(dict(x, valid=~x['valid']))


class DenseSensor(unittest.TestCase):
    def test_ue_full_depth_neighbourhood(self):
        d = np.zeros((2, 720, 1280))
        d[0, 360, 640] = .6
        d[1, 359:362, 639:642] = 1.8
        self.assertEqual(one(sample(d))['states']['deeper'], 1)
        d[1, 359, 639] = 0.
        self.assertEqual(one(sample(d))['states']['deeper'], 0)
