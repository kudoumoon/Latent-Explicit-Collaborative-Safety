import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from experiments.E4_67C9_motion.capture import calibration, collect, digest, manifest, read


class TestMotionCapture(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[394., 0., 311.5], [0., 394., 179.5], [0., 0., 1.]])
        self.t = np.arange(49)/24
        self.view = np.repeat(np.eye(4)[None], 49, axis=0)
        self.view[:, 2, 3] = self.t-2

    def test_spatial_temporal_mapping(self):
        p, k = calibration(self.k, self.view, self.t)
        self.assertEqual(p.shape, (13, 4, 4))
        np.testing.assert_allclose(p[:, 2, 3], np.arange(13)/15)
        np.testing.assert_allclose(k[:2, 2], [.5, .5])
        np.testing.assert_allclose([k[0, 0]*832, k[1, 1]*480], [394*4/3]*2)
        self.assertEqual(self.view[-1, 2, 3], 0.)

    def test_bad_camera_and_sampling(self):
        for k, camera, t in [(np.eye(3), self.view, self.t), (self.k, self.view, self.t[:-4]),
                             (self.k, self.view, self.t+.01), (self.k, self.view[::-1], self.t)]:
            with self.assertRaises(ValueError):
                calibration(k, camera, t)
        self.view[1, 1, 1] = -1
        with self.assertRaises(ValueError):
            calibration(self.k, self.view, self.t)

    def test_manifest_and_numeric_boundary(self):
        data = json.dumps({f'{i:03d}': 'f'*64 for i in range(321)}).encode()
        index = Mock(read_bytes=Mock(return_value=data))
        with unittest.mock.patch.object(Path, 'read_bytes', return_value=data):
            self.assertEqual(manifest(Path('.'), digest(data), 0, 1), {'000': 'f'*64})
            self.assertEqual(len(manifest(Path('.'), digest(data), 1, 321)), 320)
            with self.assertRaises(ValueError):
                manifest(Path('.'), digest(data), 1, 322)
            with self.assertRaises(ValueError):
                manifest(Path('.'), '0'*64, 1, 321)
        one = json.dumps({'000': 'a'*64}).encode()
        with unittest.mock.patch.object(Path, 'read_bytes', return_value=one):
            self.assertEqual(manifest(Path('.'), digest(one), 0, 1), {'000': 'a'*64})
            with self.assertRaises(ValueError):
                manifest(Path('.'), digest(one), 1, 321)
        obs = io.BytesIO()
        np.savez(obs, rgb=np.zeros(1), K_rgb=self.k, t_s=self.t, camera_cv=self.view, label=1)
        index.read_bytes.return_value = obs.getvalue()
        with self.assertRaisesRegex(ValueError, 'observation fields'):
            read(index, digest(obs.getvalue()))
        with self.assertRaisesRegex(ValueError, 'observation digest'):
            read(index, '0'*64)

    def test_full_tokens_and_native_tail(self):
        class Block(torch.nn.Module):
            def forward(self, x, **kwargs):
                return x, None

        block = Block()
        dit = SimpleNamespace(double_blocks={33: block})
        z = torch.arange(32, dtype=torch.bfloat16).view(1, 32, 1, 1, 1).expand(1, 32, 13, 30, 52)
        x = torch.arange(13, dtype=z.dtype).repeat_interleave(1560).view(1, -1, 1)
        x = x.expand(1, 13*1560, 2048)

        def write():
            block(x, ar_vision_inference=False)
            y, _ = block(x, ar_vision_inference=True, cache_vision=True, block_idx=33)
            return y[0, -6240:].reshape(4, 30, 52, 2048)

        data = collect(dit, write, z, True)
        self.assertEqual(set(data), {'H', 'Z'})
        self.assertEqual(data['H'][:, 0, 0, 0].tolist(), list(range(13)))
        self.assertEqual(data['Z'][-1, 0, 0].tolist(), list(range(32)))
        self.assertTrue(all(t.is_contiguous() for t in data.values()))
        with self.assertRaisesRegex(ValueError, 'latent or tail'):
            collect(dit, lambda: write()+1, z, False)
        self.assertFalse(block._forward_hooks)
