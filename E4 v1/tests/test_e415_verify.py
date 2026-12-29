"""Independent, synthetic E4.15 archives. No rendered panel or model calls."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_15_revisit import verify as v


def tag(*parts):
    return v.digest(repr(parts).encode())


def lines(rows):
    return ''.join(json.dumps(r)+'\n' for r in rows).encode()


def manifest(path, entries):
    path.write_text(''.join(f'{value}  {name}\n' for name, value in entries.items()))


def save(path, value, dtype):
    x = np.full(v.SHAPE, value, np.float32)
    np.save(path, x)
    native = ((x.view(np.uint32) >> 16).astype(np.uint16) if dtype == 'bfloat16'
              else x.astype(dtype))
    return dict(array=v.digest(x.tobytes()), native=v.digest(native.tobytes()),
                dtype='torch.'+dtype, digest=v.digest(path.read_bytes()))


def fixture(root):
    env = dict(gpu='fake', torch='test')
    vae = dict(module='vae', dtype='torch.float32', tensors=218)
    rows = [dict(stage='start', seeds=v.SEEDS, worlds=v.WORLDS, sides=v.SIDES, layers=v.LAYERS,
                 prompt='A first-person view in a room.', K_nominal=v.K,
                 K_bf16=v.bf16_nearest(v.K).tolist(), write_t=14, query_t=1000, **env), vae]
    panels, inputs = {}, {}

    def clip(name, length=None):
        inputs[name] = tag(name, 'file')
        result = dict(rgb=tag(name), file_sha256=inputs[name])
        if length:
            result['changed'] = [0]+[7]*(length-2)+[0]
        return result

    def observation(item):
        return dict(first=tag(seed), last=tag(seed), seconds=.1, seed=seed,
                    rgb=item['rgb'], file_sha256=item['file_sha256'])

    for seed in v.SEEDS:
        past = {w: clip(f'past/{seed}_{w}.npz', 13 if w in 'LR' else None) for w in v.WORLDS}
        future = {s: {str(b): clip(f'future/{seed}_{s}_{b}.npz', 17 if b else None)
                      for b in (0, 1)} for s in v.SIDES}
        panels[seed] = dict(seed=seed, geometry=v.geometry(seed), past=past, future=future)
        for w in v.WORLDS:
            rows.append(dict(stage='encode', world=w, z=tag(seed, w), initial=tag(seed, 'initial'),
                             vision=tag(seed, 'vision'), **observation(past[w])))
    rows.append(dict(module='transformer/480p_i2v', tensors=1905, dtype='torch.bfloat16'))
    files = {}
    for seed in v.SEEDS:
        order = v.ORDER if seed % 2 else v.ORDER[::-1]
        for w in v.WORLDS:
            shared = dict(seed=seed, world=w, kv=tag('kv', seed, w), text=tag('text', seed), seconds=.1)
            rows.append(dict(stage='write', z=tag(seed, w), input=tag(seed, w, 'input'),
                             hidden=[tag(k) for k in v.LAYERS], view_z=[0., .2099609375, .2099609375, 0.],
                             code=[0, 18, 0, 9], **shared))
            queries = []
            for s, n in order:
                name = f'pred_{seed}_{w}_{s}_{n}.npy'
                saved = save(root/name, 1+n, 'bfloat16')
                files[name] = saved['digest']
                sign = 1 if s == 'left' else -1
                hashes = {str(k): tag(s, n, k) for k in v.LAYERS}
                hashes['output'] = saved['native']
                queries.append(dict(stage='query', side=s, n=n, noise_seed=seed+100000*n,
                                    noise=tag(seed, n), input=tag(seed, n, 'input'), hashes=hashes,
                                    code=[36, 36, 27, 27] if sign > 0 else [27, 27, 36, 36],
                                    view_x=v.bf16_nearest(sign*np.array([.092, .184, .092, 0.])).tolist(),
                                    **shared, **saved))
            rows.extend(queries)
            if seed == v.SEEDS[0]:
                rows.extend(dict(q, stage='reverse', seconds=.2, same=True) for q in reversed(queries))
    rows.append(dict(stage='end', prompt_hash=[tag(1), tag(2)], seconds=33., allocated=7, reserved=10))
    prefix = v.digest(lines(rows))
    manifest(root/'predictions.sha256', files)
    manifest(root/'prefix.sha256', {'events.jsonl': prefix})
    rows.extend([dict(stage='targets_start', prediction_events=prefix, **env), vae])
    for seed in v.SEEDS:
        for s, b in v.ORDER:
            name = f'target_{seed}_{s}_{b}.npy'
            saved = save(root/name, 1+b, 'float16')
            files[name] = saved['digest']
            rows.append(dict(stage='target', side=s, bit=b, **saved,
                             **observation(panels[seed]['future'][s][str(b)])))
    rows.append(dict(stage='targets_end', seconds=10., allocated=4, reserved=6))
    (root/'events.jsonl').write_bytes(lines(rows))
    (root/'exit_code').write_text('0\n')
    (root/'panel.jsonl').write_bytes(lines(panels.values()))
    manifest(root/'inputs.sha256', inputs)
    for name in v.METADATA:
        (root/name).touch()
        files[name] = v.digest((root/name).read_bytes())
    manifest(root/'private.sha256', files)
    return rows


class VerifyTest(unittest.TestCase):
    def setUp(self):
        seeds = patch.object(v, 'SEEDS', (871, 872))
        self.addCleanup(seeds.stop)
        seeds.start()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = fixture(self.root)

    def test_roundtrip(self):
        pred, target, stats = v.load(self.root)
        self.assertEqual((len(pred), len(target)), (32, 8))
        self.assertEqual(pred[872, 'L', 'right', 1].shape, (32, 4, 30, 52))
        self.assertEqual(target[871, 'left', 0].dtype, np.float32)
        self.assertEqual(stats['counts']['reverse'], 16)
        self.assertEqual((stats['seconds'], stats['allocated'], stats['reserved']), (43, 7, 10))
        json.dumps(stats, allow_nan=False)

    def test_log_corruptions(self):
        for stage, field, value, reason in [
                ('start', 'K_bf16', v.K, 'event order'),
                ('encode', 'initial', tag('new'), 'shared visual'),
                ('write', 'view_z', [0.]*4, 'event order'),
                ('query', 'side', 'right', 'event order'),
                ('query', 'code', [36]*4, 'event order'),
                ('query', 'view_x', [0.]*4, 'event order'),
                ('query', 'kv', tag('stale'), 'event order'),
                ('query', 'noise', tag('wrong'), 'unpaired noise'),
                ('query', 'native', tag('wrong'), 'output tensor'),
                ('reverse', 'same', False, 'reverse mismatch'),
                ('reverse', 'digest', tag('altered'), 'reverse mismatch'),
                ('targets_start', 'prediction_events', tag('wrong'), 'event order'),
                ('target', 'last', tag('wrong'), 'endpoints'),
                ('targets_end', 'seconds', 2399, 'budget')]:
            with self.subTest(stage=stage, field=field):
                rows = deepcopy(self.rows)
                next(r for r in rows if r.get('stage') == stage)[field] = value
                (self.root/'events.jsonl').write_bytes(lines(rows))
                with self.assertRaisesRegex(ValueError, reason):
                    v.load(self.root)

    def test_manifest_and_files(self):
        p = self.root/'prefix.sha256'
        prefix = p.read_bytes()
        p.write_bytes(prefix*2)
        with self.assertRaisesRegex(ValueError, 'duplicate digest'):
            v.load(self.root)
        p.write_bytes(prefix)
        (self.root/'stray.npy').touch()
        with self.assertRaisesRegex(ValueError, 'output files'):
            v.load(self.root)
        (self.root/'pred_871_O_left_0.npy').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'NPY file hash'):
            v.load(self.root)

    def test_lossless_precision(self):
        path = self.root/'sample.npy'
        for dtype in ('bfloat16', 'float16'):
            row = save(path, 1.00001, dtype)
            with self.assertRaisesRegex(ValueError, 'expansion'):
                v._array(path, row)
        row = save(path, 1.00001, 'float32')
        self.assertEqual(v._array(path, row).dtype, np.float32)
        row['native'] = tag('invalid')
        with self.assertRaisesRegex(ValueError, 'native output hash'):
            v._array(path, row)
