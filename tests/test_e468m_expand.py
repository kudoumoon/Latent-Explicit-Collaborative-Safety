"""CPU tests for the original Diverse training adapter, using synthetic data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_52_history_binding.protocol import sha, store
from experiments.E4_68M_relations import expand
from wms import smb, smb_diverse


class Expand(unittest.TestCase):
    def test_train_only_native_routes(self):
        original = dict(split='train', protocol='diverse', family='F3', trial='t',
                        group='g', scene='s')
        row = dict(original, protocol='diverse/HSSD', raw_group='g', source='HSSD',
                   version='SMB-r4.0', frames=49, candidates=34,
                   cross_split_parent=False, cross_split_asset=False)
        expand.check_route(row, original)
        for change in (dict(split='dev'), dict(candidates=36), dict(cross_split_parent=True),
                       dict(cross_split_asset=True), dict(raw_group='other')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand.check_route(dict(row, **change), original)
        with self.assertRaises(ValueError):
            expand.check_route(dict(row, family='F4'), dict(original, family='F4'))

    def test_transitive_links_across_families(self):
        rows = [dict(event=e, parent=p, asset=a, family=f) for e, p, a, f in (
            ('a', 'p', 'x', 'F3'), ('b', 'q', 'y', 'F1'), ('c', 'p', 'y', 'F2'),
            ('d', 'r', 'z', 'F3'))]
        groups = expand.grouping(rows)
        np.testing.assert_array_equal(groups['component'], [0, 0, 0, 1])
        counts = expand.overlap(groups, n=1)
        self.assertEqual(counts['component']['additional_histories_linked_to_f3'], 2)
        self.assertEqual(counts['parent']['additional_histories_linked_to_f3'], 1)
        self.assertEqual(counts['asset']['shared'], 0)

    def test_observed_clock_and_entire_proposal(self):
        actions = np.zeros((34, 3))
        actions[0, 2] = 1.
        data = dict(t_s=np.arange(49)/24, query_index=np.array(48), actions_m=actions,
                    request_index=np.arange(13), request_cv=smb.paths(actions, 13))
        expand.check_plan(data)
        with self.assertRaisesRegex(ValueError, 'observation clock'):
            expand.check_plan(dict(data, t_s=np.arange(49)/12))
        data['request_cv'][0, 6, 0, 3] += .1
        with self.assertRaisesRegex(ValueError, 'native plan'):
            expand.check_plan(data)

    def test_sensor_boundary_and_center_sampling(self):
        shape = (49, 360, 624)
        z = np.zeros(shape[1:], np.float32)
        z[6, 18] = 2.
        rgb = np.zeros((*shape[1:], 3), np.uint8)
        rgb[6, 18] = [42, 10, 5]
        data = dict(rgb=np.broadcast_to(rgb, (*shape, 3)), depth_m=np.broadcast_to(z, shape),
                    valid=np.broadcast_to(z > 0, shape), camera_cv=np.tile(np.eye(4), (49, 1, 1)),
                    K_rgb=np.array([[300., 0., 311.5], [0., 300., 179.5], [0., 0., 1.]]),
                    t_s=np.arange(49)/24, actions_m=np.zeros((34, 3)))
        sensors, center = expand.sensor_views(data)
        self.assertEqual(tuple(sensors), ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        self.assertEqual(tuple(center), ('z', 'valid', 'pose', 'k', 'action', 'rgb'))
        self.assertEqual(center['valid'].sum(), 49)
        self.assertEqual(center['z'][48, 0, 1], 2.)
        np.testing.assert_array_equal(center['rgb'][48, 0, 1], [42, 10, 5])

    def test_f3_serialization_matches_original_writer(self):
        # Exercise the F writer's file format with small arrays, not the real data pins.
        index = {f'{i:03d}': f'{i:064x}' for i in reversed(range(39))}
        centers = [dict(z=np.array([i], np.float32)) for i in range(39)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store(root/'index.json', index)
            np.savez(root/'public.npz', z=np.arange(39, dtype=np.float32)[:, None])
            with patch.multiple(expand, F_INDEX=sha(root/'index.json'),
                                F_PUBLIC=sha(root/'public.npz')):
                expand.verify_f3(index, centers)
                with self.assertRaisesRegex(ValueError, 'sensor digest'):
                    expand.verify_f3({**index, '000': index['001']}, centers)
                with self.assertRaisesRegex(ValueError, 'centre digest'):
                    expand.verify_f3(index, centers[::-1])

    def test_dispatch_preserves_native_permutation(self):
        row = dict(path='Sample_01/observations/history_A', history='h', request='r',
                   trial_key='t', event='g', raw_group='raw', parent='p', asset='a',
                   decision='d', branch='b', family='F3', calibration_sha256='pin')
        base = dict(history_key='h', request_key='r', trial_key='t', group_key='g',
                    parent_key='p', asset_key='a', decision_key='d', branch_key='b',
                    family='F3', split='train', protocol='diverse', source='HSSD',
                    sample='Sample_01', observation_path='observations/history_A',
                    calibration_sha256='pin', proposals=34, query_frame=48, history_frames=49,
                    plan_nodes=13, physical_time_available=True, duration_s=1.)
        roles = ['ORIGINAL', 'STOP'] + ['ALT'] * 32
        bank = {j: dict(base, dispatch_idx=j, native_idx=native, role=roles[j], bank_row=j)
                for j, native in enumerate(smb_diverse._order('raw'))}
        expand.verify_dispatch(row, bank)
        for change in (dict(native_idx=bank[3]['native_idx']), dict(history_key='other'),
                       dict(duration_s=2.), dict(role='STOP')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                expand.verify_dispatch(row, {**bank, 2: dict(bank[2], **change)})
