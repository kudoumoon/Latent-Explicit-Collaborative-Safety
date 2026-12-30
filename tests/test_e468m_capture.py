"""CPU checks for M's observation-only capture and compact native storage."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import sha, store
from experiments.E4_68M_relations import capture


class Capture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'data'/'sensors'
        self.root.mkdir(parents=True)
        self.index = self.root/'index.json'
        self.entries = {f'{i:03d}': f'{i:064x}' for i in range(195)}
        store(self.index, self.entries)
        self.pin = sha(self.index)

    def test_four_new_batches_only(self):
        keys = []
        for start in (39, 78, 117, 156):
            jobs = capture.manifest(self.root, self.pin, start, start+39)
            self.assertEqual(len(jobs), 39)
            self.assertEqual(next(iter(jobs)), f'{start:03d}')
            self.assertEqual(jobs, {key: self.entries[key] for key in jobs})
            keys.extend(jobs)
        self.assertEqual(keys, [f'{i:03d}' for i in range(39, 195)])
        for bounds in [(0, 39), (40, 79), (39, 77), (39, 117), (156, 196), (195, 234)]:
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, 'new batch'):
                capture.manifest(self.root, self.pin, *bounds)

    def test_pin_and_entire_roster(self):
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            capture.manifest(self.root, '0'*64, 39, 78)
        for entries in [dict(self.entries, extra='f'*64),
                        {k: v for k, v in self.entries.items() if k != '000'},
                        {**self.entries, '194': 'x'*64}]:
            self.index.write_text(json.dumps(entries, sort_keys=True) + '\n')
            with self.assertRaisesRegex(ValueError, 'roster'):
                capture.manifest(self.root, sha(self.index), 39, 78)
        other = self.root.parent/'index.json'
        self.index.rename(other)
        self.index.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'sensor index'):
            capture.manifest(self.root, sha(other), 39, 78)

    def test_only_native_observations(self):
        path = self.root/'039.npz'
        observation = dict(rgb=np.zeros((49, 360, 624, 3), np.uint8),
                           camera_cv=np.tile(np.eye(4), (49, 1, 1)),
                           K_rgb=np.array([[300., 0., 311.5], [0., 300., 179.5], [0., 0., 1.]]),
                           t_s=np.arange(49)/24)
        np.savez_compressed(path, **observation)
        frames, poses, _ = capture.read(path, sha(path))
        self.assertEqual((len(frames), len(poses)), (49, 13))
        del frames
        with self.assertRaisesRegex(ValueError, 'digest'):
            capture.read(path, '0'*64)
        observation['rgb'] = observation['rgb'][:1]
        for change, error in [({}, 'native frames'), (dict(actions_m=[0]), 'observation fields'),
                              (dict(t_s=np.arange(49)/12), '49 frames')]:
            np.savez(path, **{**observation, **change})
            with self.assertRaisesRegex(ValueError, error):
                capture.read(path, sha(path))

    def test_exact_slots_and_native_storage(self):
        values = torch.arange(13, dtype=torch.bfloat16)[:, None, None, None]
        state = {key: (values + 16*j).expand(13, 30, 52, 2048)
                 for j, key in enumerate(('B9', 'B21', 'H'))}
        state['Z'] = torch.zeros(1)
        taps = capture.compact(state)
        self.assertEqual(tuple(taps), ('B9', 'B21', 'H'))
        for j, tensor in enumerate(taps.values()):
            self.assertEqual(tensor.dtype, torch.bfloat16)
            self.assertEqual(tensor.shape, (5, 30, 52, 2048))
            self.assertEqual(tensor[:, 0, 0, 0].tolist(), [16*j+i for i in (0, 6, 9, 11, 12)])
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel()*2)
        for bad in [state['B9'][:5], values.float().expand(13, 30, 52, 2048)]:
            with self.assertRaisesRegex(ValueError, 'native HY grid'):
                capture.compact({**state, 'B9': bad})
