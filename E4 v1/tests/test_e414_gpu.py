"""Synthetic E4.14 archive checks. No model import, CUDA, or panel data."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_14_material import verify_gpu as check


def sign(folder, names, output):
    lines = [f'{check.digest((folder/name).read_bytes())}  {name}\n' for name in sorted(names)]
    output.write_text(''.join(lines))


def fixture(root, panel, keys):
    commit = '7'*40
    (root/'exit_code').write_text('0')
    for file in (root/'commit', root/'panel.commit', panel/'commit'):
        file.write_text(commit)
    for name, path in check.SOURCES.items():
        (root/name).write_bytes(path.read_bytes())
    (root/'assets.sha256').write_bytes(
        (check.REPO/'outputs/E4_01_dit/run_20261217_075947_674762/assets.sha256').read_bytes())
    score, clips = panel/'scored', panel/'clips'
    score.mkdir()
    clips.mkdir()
    for key in keys:
        (clips/f'{key}.npz').write_text(key)
    sign(clips, [f'{k}.npz' for k in keys], score/'clips.sha256')
    (root/'clips.sha256').write_bytes((score/'clips.sha256').read_bytes())
    (score/'summary.json').write_text(json.dumps(dict(eligible=True, clips=len(keys))))
    sign(score, ['summary.json', 'clips.sha256'], panel/'scored.sha256')
    check.preflight(panel, root)
    events = [dict(stage='start', clips=keys, layers=[27, 33], seed=414, gpu='fixture',
                   torch='fixture', prompt='A first-person view in a room.', timestep=14),
              dict(module='vae', dtype='torch.float32', tensors=218),
              dict(stage='encoder', bucket=[480, 832], vision_size=dict(height=384, width=384),
                   patch=[14, 14], stride=[14, 14], grid=[27, 27], vision_dtype='torch.float16',
                   vae_autocast='torch.float16', latent_dtype='torch.bfloat16',
                   aggregate='float64', resample=3)]
    writes = [dict(module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)]
    for i, key in enumerate(keys):
        desc = {k: np.full((2, w), i+1., dtype=np.float64) for k, w in check.WIDTHS.items()}
        path = root/f'desc_{key}.npz'
        np.savez(path, **desc)
        h = {name: check.digest(x.tobytes()) for name, x in desc.items()}
        eye = [0.]*4 if i else [1.05*(j/9)**2*(3-2*j/9) for j in range(4)]
        common = dict(clip=key, z=key, initial=key, vision=key, eye=eye)
        event = dict(stage='encode', **common, rgb=key, input_sha256=check.digest(key.encode()),
                     weights=key, vision_weights=key, pixels=key, vit=key,
                     weight_sum=[4., 4.], vision_weight_sum=[2., 2.],
                     desc={k: h[k] for k in ('vit', 'vae')}, seconds=3., vit_seconds=1., vae_seconds=2.)
        events.append(event)
        wr = dict(stage='write', **common, view=key, kv=key, hidden={'27': key, '33': key},
                  desc=h, digest=check.digest(path.read_bytes()), sizes={k: v.nbytes for k, v in desc.items()},
                  K=[[.51171875, 0., .5], [0., .890625, .5], [0., 0., 1.]],
                  view_z=check.bf16(-.4*np.array(eye)).tolist(), code=[0]*4 if i else [0, 9, 9, 9],
                  seconds=1., cache_seconds=1., pool_seconds=1., audit_seconds=1.)
        writes.append(wr)
        if i == 0:
            events.append(dict(event, stage='repeat_encode', same=True))
            writes.append(dict(wr, stage='repeat_write', same=True))
            del writes[-1]['digest']
    events.extend(writes)
    events.append(dict(stage='end', clips=len(keys), writes=len(keys)+1, seconds=30.,
                       allocated=1, reserved=2, prompt_hash=keys))
    return events


class VerifyGPU(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.panel = self.root/'panel'
        self.panel.mkdir()
        stack.enter_context(patch.object(check, 'COUNT', 2))
        stack.enter_context(patch.object(check, 'ADVANCES', 1))
        stack.enter_context(patch.object(check, 'SOURCES', {'gpu.py': check.SOURCES['gpu.py']}))
        self.keys = ['0'*64, '1'*64]
        self.events = fixture(self.root, self.panel, self.keys)
        self.sign()

    def sign(self):
        (self.root/'events.jsonl').write_text('\n'.join(map(json.dumps, self.events)))
        names = [p.name for p in self.root.iterdir()
                 if p.is_file() and p.name not in ('exit_code', 'private.sha256')]
        sign(self.root, names, self.root/'private.sha256')

    def load(self):
        return check.load(self.root, set(self.keys))

    def test_archive(self):
        desc, stats = self.load()
        self.assertEqual(desc[self.keys[0]]['b27'].shape, (2, 2048))
        self.assertEqual(stats['writes'], 3)
        self.assertEqual(stats['counts']['repeat_encode'], 1)
        self.assertEqual(stats['descriptor_bytes']['vit'], 18432)
        json.dumps(stats, allow_nan=False)

    def test_manifest_and_commit(self):
        path = self.root/f'desc_{self.keys[0]}.npz'
        with path.open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'descriptor file'):
            self.load()
        (self.root/'panel.commit').write_text('9'*40)
        with self.assertRaisesRegex(ValueError, 'commit'):
            self.load()

    def test_semantic_corruption(self):
        for stage, field, value, error in [
            ('repeat_encode', 'weights', self.keys[-1], 'non-repeatable'),
            ('repeat_write', 'kv', self.keys[-1], 'non-repeatable'),
            ('write', 'code', [0]*4, 'action'),
            ('write', 'view_z', [0]*4, 'camera transform'),
            ('write', 'view', self.keys[-1], 'non-repeatable'),
            ('write', 'initial', self.keys[-1], 'event order'),
            ('end', 'writes', 1, 'event order')]:
            row = next(r for r in self.events if r.get('stage') == stage)
            old = row[field]
            row[field] = value
            self.sign()
            with self.assertRaisesRegex(ValueError, error):
                self.load()
            row[field] = old

    def test_gate(self):
        score = self.panel/'scored'
        (score/'summary.json').write_text('{"eligible": false, "clips": 2}')
        sign(score, ['summary.json', 'clips.sha256'], self.panel/'scored.sha256')
        with self.assertRaisesRegex(ValueError, 'CPU screen'):
            check.preflight(self.panel, self.root)
