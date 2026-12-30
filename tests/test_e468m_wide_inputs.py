"""Synthetic CPU regression for the centre-only M3 geometry."""
import io
import unittest

import numpy as np
import torch

from experiments.E4_68F_relations import learn as f
from experiments.E4_68M_relations import wide_inputs as wide


def observations(n):
    k = np.array([[320., 0., 311.5], [0., 320., 179.5], [0., 0., 1.]])
    z = np.zeros((n, 49, 30, 52), np.float32)
    z[:, :, 15, 26] = 1.
    z[:, 36, 15, 26] = 1.5
    z[:, 42, 15, 26] = 1.25
    z[:, :, 17, 25] = .75
    z[:, 42, 17, 25] = 0.
    action = np.zeros((n, 34, 3))
    action[:, 0, 2] = 1.
    action[:, 2:, 0] = np.linspace(-1., 1., 32)
    return dict(z=z, valid=z > 0, pose=np.tile(np.eye(4), (n, 49, 1, 1)),
                k=np.tile(k, (n, 1, 1)), action=action)


class WideInputs(unittest.TestCase):
    def test_f3_prefix_bitwise_replay(self):
        # Include one non-F3 row whose final frame is different. No padding.
        x = observations(40)
        x['pose'][:, 0, 0, 3] = .0625
        x['z'][:, 36, 15, 26] += np.arange(40) % 3 * .25
        x['z'][39, -1, 15, 26] = 2.
        stream = io.BytesIO()
        np.savez(stream, **x, rgb=np.array([object()]))
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            values = wide.public_geometry(data, 'cpu')
            self.assertTrue(wide.verify_f3(data, values))
            self.assertTrue(all(len(v) == 40 for v in values))
            values[-1][0, 0, 0, 0] = 1.
            with self.assertRaisesRegex(ValueError, 'F3 replay motion'):
                wide.verify_f3(data, values)

    def test_mask_moving_camera_per_window(self):
        x = observations(4)
        x['pose'][1, 36, 0, 3] = .1
        x['pose'][2, 42, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        x['pose'][3, 47, 2, 3] = .25
        base = f.geometry(*f.arrays(x, 'cpu'))
        obs, command, bias, arrival, _, _, motion = wide.public_geometry(x, 'cpu')
        for actual, expected in zip((obs[..., :8], command, bias, arrival),
                                    (base[0][..., :8], *base[1:]), strict=True):
            self.assertTrue(torch.equal(actual, expected))
        expected = base[0][..., 8:].clone()
        expected[1, ..., 2:4] = 0.
        expected[3, ..., 6:8] = 0.
        self.assertTrue(torch.equal(obs[..., 8:], expected))
        mask = wide.motion_mask(x)
        np.testing.assert_array_equal(mask.sum(1), [1, 0, 0, 1])
        self.assertTrue(motion[0].any())
        self.assertTrue(torch.equal(motion[0], motion[3]))
        self.assertFalse(motion[1:3].any())
        self.assertFalse(motion[..., 17*52+25].any())  # one missing depth
        x['z'][0, [36, 42], 15, 26] = 1.
        self.assertTrue(wide.motion_mask(x)[0].any())
        self.assertFalse(wide.public_geometry(x, 'cpu')[-1][0].any())

    def test_unrelated_last_frames_and_permutation(self):
        x = observations(4)
        # Keep only the varying surface on the path so the nearest point changes.
        x['z'][:, -1, 17, 25] = 0.
        x['valid'][:, -1, 17, 25] = False
        x['z'][:, -1, 15, 26] = [1., 1.5, 2., 2.5]
        x['action'][3, 0, 2] = 2.
        x['k'][2, 0, 0] = 360.
        values = wide.public_geometry(x, 'cpu')
        self.assertNotEqual(values[4][0, 0], values[4][1, 0])
        self.assertNotEqual(values[5][0, 0], values[5][1, 0])
        order = [2, 1, 3, 0]
        changed = wide.public_geometry({k: v[order] for k, v in x.items()}, 'cpu')
        for old, new in zip(values, changed, strict=True):
            self.assertTrue(torch.equal(old[order], new))

    def test_no_missing_geometry_or_malformed_pose_fallback(self):
        for field, index, value, reason in (
            ('z', (0, 36, 0, 0), np.nan, 'nonfinite'),
            ('valid', (0, 42, 0, 0), True, 'depth'),
            ('pose', (0, 42, 0, 0), -1., 'pose'),
            ('pose', (0, 48, 1, 3), .2, 'pose'),
            ('k', (0, 0, 0), 0., 'intrinsics'),
        ):
            x = observations(1)
            x[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaisesRegex(ValueError, reason):
                wide.public_geometry(x, 'cpu')
        x = observations(1)
        x['z'][:, -1] = 0.
        x['valid'][:, -1] = False
        with self.assertRaisesRegex(ValueError, 'depth'):
            wide.public_geometry(x, 'cpu')
