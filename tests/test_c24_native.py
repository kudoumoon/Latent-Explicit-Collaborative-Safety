import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C24_reader import native as n


def scene():
    moves = np.tile([0., 1.], (34, 1))
    moves[1] = 0.
    moves[6:20, 0] = np.linspace(.1, .7, 14)
    moves[20:, 0] = -moves[6:20, 0]
    k = np.array([[430., 0., 415.5], [0., 430., 239.5], [0., 0., 1.]])
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[:, :3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    poses[1, :3, 3] = [.05, -.1, .03]
    return k, poses, moves


class NativeProjection(unittest.TestCase):
    def test_full_projection_and_segment_mass(self):
        inputs = scene()
        old, g = addresses(*inputs)
        q, camera, segment = n._projection(*inputs)
        np.testing.assert_array_equal(q, old)
        np.testing.assert_array_equal(camera, g)
        np.testing.assert_array_equal(q.sum(2), segment.sum(2))
        self.assertFalse(segment[1].any())
        self.assertTrue((segment[0].sum(0) > 0).all())
        # The nearest sample at depth .225 projects to the first quarter.
        # A centre ray past the terminal centre belongs to the last quarter.
        self.assertTrue(segment[0, 7*26+12, 0] > 0)
        self.assertTrue(segment[0, 7*26+12, 3] > 0)

    def test_ranking_padding_and_candidate_independence(self):
        k, poses, moves = scene()
        data = n.project(k, poses, moves, 96)
        q, g = addresses(k, poses, moves)
        for a in range(34):
            mass = q[a].sum(1, dtype=np.int64)
            ids = np.argsort(-mass, kind='stable')[:min(96, (mass > 0).sum())]
            np.testing.assert_array_equal(data['ids'][a, data['mask'][a]], ids)
            np.testing.assert_array_equal(data['q'][a, :len(ids)], q[a, ids]/4.)
            np.testing.assert_array_equal(data['geo'][a, :len(ids)], g[ids])
            self.assertEqual(data['width'][a], (mass > 0).sum())
        np.testing.assert_allclose(data['segment'].sum(2), data['mask'])
        for key in ('q', 'geo', 'segment'):
            self.assertFalse(data[key][~data['mask']].any())
        self.assertTrue((data['ids'][~data['mask']] == -1).all())
        self.assertFalse(data['mask'][1].any())
        perm = np.arange(34)
        perm[6:20], perm[20:] = np.arange(19, 5, -1), np.arange(33, 19, -1)
        new = n.project(k, poses, moves[perm], 96)
        for name, values in data.items():
            np.testing.assert_array_equal(new[name], values[perm])

    def test_blind_gather_and_split_guard(self):
        keys = ['003', '011']
        fi = {i: dict(slots=2) for i in keys}
        gi = {i: dict(group=j, sha=i) for j, i in enumerate(keys)}

        def hidden(path, feature, desc, dest):
            dest[:] = int(path)

        with patch.object(n, '_panel', return_value=(fi, gi, keys)), \
                patch.object(n, '_sources', return_value={i: i for i in keys}), \
                patch.object(n, '_fields', return_value=scene()) as read, \
                patch.object(n, '_hidden', side_effect=hidden):
            data = n.load('.', 'train', k=4)
            self.assertEqual(read.call_count, 2)
            for call in read.call_args_list:
                self.assertNotIn('eval', call.args[0].name)
                self.assertEqual(call.args[2], ('K', 'poses', 'moves'))
            for j, key in enumerate(keys):
                ix = data['index'][j]
                mask = data['mask'][j]
                np.testing.assert_array_equal(data['h'][ix[mask], :, 0], int(key))
                self.assertFalse(ix[~mask].any())
            self.assertFalse(data['h'][0].any())
            data['keys'] = data['keys'][::-1]
            with self.assertRaisesRegex(ValueError, 'target split'):
                n.targets('.', data, 'train')
            self.assertEqual(read.call_count, 2)
        with self.assertRaisesRegex(ValueError, 'train/dev'):
            n.load('.', 'test')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the HY archive environment')
    def test_original_layers_old_slots_and_fp64_means(self):
        import torch
        slots = 1
        loc = torch.arange((slots+5)*1560)
        code = ((loc//1560)*10+loc//52 % 2*2+loc % 2).to(torch.bfloat16)
        blocks = {layer: {'hidden': (code+j)[:, None].expand(-1, 2048)}
                  for j, layer in enumerate(n.LAYERS)}
        dest = np.empty((390, 2, 2048))
        path = Mock()
        desc = dict(pin='raw', sha='ref', slots=slots)
        with patch.object(n, 'sha', return_value='raw'), \
                patch.object(torch, 'load', return_value={'blocks': blocks}), \
                patch.object(n, '_fields', return_value=(np.full((390, 2048), 12.5),)):
            n._hidden(path, Path('feature'), desc, dest)
        np.testing.assert_array_equal(dest[:, 0], 11.5)
        np.testing.assert_array_equal(dest[:, 1], 12.5)


class NativeScoring(unittest.TestCase):
    def test_lost_support_and_padding(self):
        ids = np.full((34, 2), -1)
        ids[0, 0] = 0
        count = np.zeros((34, 4), int)
        count[0, 2:] = [2, 1]
        labels = np.full(34, 'FREE', dtype='U7')
        labels[0] = 'BLOCK'
        legal = np.zeros_like(count, bool)
        legal[0, :3] = True
        row = n._proof(labels, count, legal, ids, ids >= 0)
        self.assertFalse(row['proof'].any())
        self.assertTrue(row['witness'][0])
        self.assertEqual(row['proof_count'][0], 1)
        self.assertEqual(row['raw_count'][0], 2)
        ids[0, 0] = 3
        with self.assertRaisesRegex(ValueError, 'illegal tile'):
            n._proof(labels, count, legal, ids, ids >= 0)

    def test_control_uses_full_untruncated_mask(self):
        legal = np.tile([True, False, True], (34, 1))
        legal[1] = False
        s = np.where(legal, [0., 0., 1.], -np.inf)
        z = np.zeros(34)
        z[1] = np.nan
        count = np.zeros_like(s)
        count[0, 2] = 5
        with patch.object(n, '_fields', return_value=(legal, z, s)):
            result = n._control(Path('control'), 'pin', legal, count)
            self.assertEqual(result['c4_top'][0], 2)
            self.assertEqual(result['c4_top'][1], -1)
            self.assertTrue(result['c4_hit'][0])
            self.assertFalse(result['c4_hit'][1])
            self.assertEqual(result['c4_risk'][0], .5)
            self.assertTrue(np.isnan(result['c4_risk'][1]))
            with self.assertRaisesRegex(ValueError, 'C4 inputs'):
                n._control(Path('control'), 'pin', ~legal, count)
