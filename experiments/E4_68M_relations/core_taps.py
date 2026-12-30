"""M7. Compact the sealed F3 train capture on CPU, without any new HY writes.

python -B -m experiments.E4_68M_relations.core_taps OUT PREP CAP

Only OUT/done.json is public. Consumers must pin that receipt before load().
"""
import io
import json
from math import prod
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, digest, sha, store
from experiments.E4_53_segment.capture import atomic
from experiments.E4_68F_relations import learn as f
from experiments.E4_68F_relations.prepare import PIN
from . import wide_bank as w
from .capture import RESERVE
from .curve_score import CAPTURE
from .expand import F_INDEX, F_ORDER, F_PUBLIC


def identity():
    check(w.LAYERS == ('B9', 'B21', 'H') and w.TAPS == f.TAPS == (0, 24, 36, 44, 48)
          and w.SLOTS == [t//4 for t in f.TAPS] and w.DT == torch.bfloat16, 'F3 layout')
    return dict(pin=PIN, order=F_ORDER, index=F_INDEX, public=F_PUBLIC, capture=CAPTURE,
                script=sha(__file__), reader=sha(w.__file__), reference=sha(f.__file__),
                layers=list(w.LAYERS), frame_ids=list(w.TAPS), dtype=str(w.DT),
                shape=[w.BATCH, len(w.TAPS), prod(w.GRID), len(w.LAYERS)*w.WIDTH])


def records(prep, cap):
    for path in (prep/'done.json', prep/'index.json', prep/'public.npz', cap/'done.json'):
        check(path.is_file() and not path.is_symlink(), 'F3 input '+path.name)
    check(sha(cap/'done.json') == CAPTURE, 'F3 capture edition')
    check(json.loads((prep/'done.json').read_bytes()) == dict(
        pin=PIN, order=F_ORDER, index=F_INDEX, public=F_PUBLIC, histories=w.BATCH)
          and sha(prep/'public.npz') == F_PUBLIC, 'F3 preparation')
    sources = w.f3_manifest(prep, F_INDEX, 0, w.BATCH)
    with np.load(prep/'public.npz') as public:
        cameras = public['k'].astype(np.float64)
    # Same pixel-centre convention as wide_bank.load_bank.
    cameras[:, :2, 2] += .5
    cameras[:, :2] /= np.array([[624.], [360.]])
    return w._records(cap, 0, F_INDEX, sources, cameras)


def read(path, pin, shape):
    check(path.is_file() and not path.is_symlink(), 'cache path '+path.name)
    raw = path.read_bytes()
    check(digest(raw) == pin, 'cache digest '+path.name)
    row = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    check(isinstance(row, torch.Tensor) and row.shape == tuple(shape) and row.dtype == w.DT
          and row.is_contiguous() and row.untyped_storage().nbytes() == 2*row.numel()
          and torch.isfinite(row).all(), 'native cache grid '+path.name)
    return row


@torch.no_grad()
def main(out, prep, cap):
    check(not any(out.resolve().is_relative_to(p.resolve()) for p in (prep, cap))
          and not (out/'done.json').exists() and not any(out.glob('*.pt'))
          and not any(out.glob('*.partial')), 'separate fresh output required')
    meta = identity()
    shape = meta['shape'][1:]
    # Leave room for the serialization headers in addition to the BF16 storage.
    budget = prod(shape)*2 + 2**20
    check(shutil.disk_usage(out).free > RESERVE + w.BATCH*budget, 'disk reserve')
    files, sources = {}, {}
    size = 0
    row = torch.empty(shape, dtype=w.DT, device='cpu')
    for path, source in records(prep, cap):
        # M3 verifies every raw hash, all 13 slots, the B33 tail and VAE digest.
        # Only B9, B21 and H at F's five slots are copied into the new storage.
        w._copy(row, path, source, full=True)
        dest = out/path.name
        check(shutil.disk_usage(out).free > RESERVE + budget, 'disk reserve')
        atomic(dest, row)
        dest.chmod(0o600)
        sources[path.name] = source['sha']
        files[path.name] = sha(dest)
        restored = read(dest, files[path.name], shape)
        check(torch.equal(row.view(torch.int16), restored.view(torch.int16)),
              'BF16 round trip '+path.name)
        del restored
        size += dest.stat().st_size
        print('verified', path.name, size, flush=True)
    check(len(files) == w.BATCH and meta == identity(), 'incomplete cache or changed code')
    store(out/'done.json', dict(**meta, files=files, sources=sources, bytes=size))


@torch.no_grad()
def load(folder, device, *, producer=None):
    """Read only the pinned cache. Reproduce F.hidden's per-layer float32 norms."""
    folder = Path(folder)
    manifest = folder/'done.json'
    check(not manifest.is_symlink(), 'cache receipt path')
    raw = manifest.read_bytes()
    meta = json.loads(raw)
    expected = identity()
    if producer is not None:
        # The sealed F3 cache predates M3's revised capture validator. Bind its
        # entire receipt, both original producers, and the current tensor layout.
        check(producer == 'm68taps1' and
              digest(raw) == '3ce25c98c4c05bcaa8229feeeeee0cbc105e2c0033b57def4b5095c6cdb3ce4d',
              'pinned F3 receipt')
        expected.update(script='037572f617f4d5780a24a200fe4957a4b29398ea99a69f9390f0d49306ba52ed',
                        reader='2e72f1894c17c7a4a14f58a4780d705b62796854a330db9b64cb0b72b8d7c28e')
    check(all(meta[k] == v for k, v in expected.items()), 'cache edition')
    names = [f'{i:03d}.pt' for i in range(w.BATCH)]
    check(set(meta['files']) == set(meta['sources']) == set(names)
          and sum((folder/name).stat().st_size for name in names) == meta['bytes'],
          'cache roster or size')
    bank = torch.empty(meta['shape'], dtype=torch.float32, device=device)
    for i, name in enumerate(names):
        row = read(folder/name, meta['files'][name], meta['shape'][1:])
        for dst, src in zip(bank[i].split(w.WIDTH, -1), row.split(w.WIDTH, -1), strict=True):
            flat = src.contiguous().to(device, torch.float32)
            dst.copy_(F.layer_norm(flat, (w.WIDTH,)))
        del row, src, flat
    return bank


if __name__ == '__main__':
    os.umask(0o077)
    torch.set_num_threads(3)
    main(*map(Path, sys.argv[1:]))
