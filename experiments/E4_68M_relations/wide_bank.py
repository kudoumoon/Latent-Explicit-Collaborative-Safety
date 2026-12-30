"""M3. Verify the two native HY formats and gather F's channels on demand."""
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, digest, sha
from experiments.E4_68F_relations.capture import manifest as f3_manifest
from experiments.E4_68G_relations.links import inputs
from . import capture
from .capture import BATCH, DT, LAYERS, SLOTS, TAPS, TOTAL, tensor_sha

# m68expand1/manifest.sha256, data/done.json
PREPARED = '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'
GRID = (30, 52)
WIDTH = 2048
FULL = list(range(0, 49, 4))


def _records(folder, start, pin, sources, cameras):
    seal = json.loads((folder/'done.json').read_bytes())
    end = start + BATCH
    check((seal['input'], seal['start'], seal['end']) == (pin, start, end)
          and set(seal['records']) == set(sources), f'capture manifest {start}:{end}')
    stream = 'equivalence' in seal
    if stream:
        from .stream_kv import verify_gate
        check(start >= 117, 'unexpected modified capture')
        verify_gate(folder,seal)
    frames = FULL if start == 0 else list(TAPS)
    rows = []
    for i in range(start, end):
        key = f'{i:03d}'
        meta, path = folder/(key+'.json'), folder/(key+'.pt')
        check(not meta.is_symlink() and not path.is_symlink(), 'capture path ' + key)
        raw = meta.read_bytes()
        check(digest(raw) == seal['records'][key], 'capture metadata ' + key)
        m = json.loads(raw)
        check(m['index'] == key and m['source'] == sources[key], 'capture source ' + key)
        check(m['slots'] == len(frames) and m['frame_ids'] == frames
              and (start == 0 or m['source_slots'] == len(FULL))
              and m['native_repeat'] is (i == start and not stream)
              and (m.get('stream_repeat') is (i == start) if stream else 'stream_repeat' not in m), 'capture clock or pilot ' + key)
        check(np.array_equal(m['model_k'], cameras[i]), 'capture camera ' + key)
        # Compact captures retain only three of the four native tail slots.
        # Their original tail digest is covered by the sealed metadata.
        check(len(m['visual']) == 3 and all(re.fullmatch('[0-9a-f]{64}', s)
              for s in (*m['visual'], m['tail'], m['sha'])), 'capture digests ' + key)
        check(m['bytes'] == path.stat().st_size, 'capture size ' + key)
        rows.append((path, m))
    check(sum(m['bytes'] for _, m in rows) == seal['bytes'], f'batch size {start}:{end}')
    return rows


def _copy(row, path, meta, full):
    key = meta['index']
    check(sha(path) == meta['sha'], 'capture payload ' + key)
    state = torch.load(path, weights_only=True, map_location='cpu')
    keys = {*LAYERS, 'Z'} if full else set(LAYERS)
    check(isinstance(state, dict) and set(state) == keys, 'capture keys ' + key)
    for name, value in state.items():
        channels = 32 if name == 'Z' else WIDTH
        check(isinstance(value, torch.Tensor) and value.dtype == DT and value.device.type == 'cpu'
              and value.shape == (meta['slots'], *GRID, channels), f'native grid {key} {name}')
        check(torch.isfinite(value).all(), f'nonfinite {key} {name}')
    if full:
        check(tensor_sha(state['H'][-4:]) == meta['tail']
              and tensor_sha(state['Z'].permute(3, 0, 1, 2)) == meta['visual'][0],
              'F3 native digests ' + key)
    for dst, name in zip(row.split(WIDTH, dim=-1), LAYERS, strict=True):
        src = state[name][SLOTS] if full else state[name]
        dst.copy_(src.flatten(1, 2))


@torch.no_grad()
def load_bank(data, prep, cap, batches):
    """Load F3 first, then the four ordered M batches. Never read scoring files."""
    data, prep, cap = map(Path, (data, prep, cap))
    check(len(batches) == (TOTAL - BATCH)//BATCH, 'four M captures required')
    raw = (data/'done.json').read_bytes()
    check(digest(raw) == PREPARED, 'M preparation')
    info = json.loads(raw)
    old = inputs(prep, cap)
    check(all(old[k] == v for k, v in info['f3'].items()), 'F3 preparation')
    check(sha(data/'public.npz') == info['public'], 'M public')
    with np.load(data/'public.npz') as public:
        cameras = public['k'].astype(np.float64)
    # Same pixel-centre normalization as E4_67C9_motion.capture.calibration.
    cameras[:, :2, 2] += .5
    cameras[:, :2] /= np.array([[624.], [360.]])
    first = f3_manifest(prep, old['index'], 0, BATCH)
    sensors = data/'sensors'
    index = json.loads((sensors/'index.json').read_bytes())
    check(all(index[k] == v for k, v in first.items()), 'F3 sensor prefix')
    records = _records(cap, 0, old['index'], first, cameras)
    for start, folder in zip(range(BATCH, TOTAL, BATCH), batches, strict=True):
        sources = capture.manifest(sensors, info['index'], start, start+BATCH)
        records.extend(_records(Path(folder), start, info['index'], sources, cameras))

    bank = torch.empty(TOTAL, len(TAPS), GRID[0]*GRID[1], len(LAYERS)*WIDTH,
                       device='cpu', dtype=DT)
    for i, (path, meta) in enumerate(records):
        _copy(bank[i], path, meta, i < BATCH)
        if (i+1) % BATCH == 0:
            print('verified HY', i+1, flush=True)
    return bank


@torch.no_grad()
def select(bank, rows, device):
    """Preserve row order and repetitions with at most one history in scratch space."""
    check(bank.device.type == 'cpu' and bank.dtype == DT and bank.ndim == 4
          and bank.size(1) == len(TAPS) and bank.size(-1) == len(LAYERS)*WIDTH, 'native bank')
    if isinstance(rows, torch.Tensor):
        check(rows.device.type == 'cpu' and not rows.is_floating_point() and not rows.is_complex(),
              'CPU integer rows')
        rows = rows.numpy()
    check(isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype.kind in 'iu',
          'integer row vector')
    ids = rows.tolist()
    check(all(0 <= i < len(bank) for i in ids), 'row outside bank')
    out = torch.empty(len(ids), *bank.shape[1:], dtype=torch.float32, device=device)
    for j, i in enumerate(ids):
        # Transfer BF16 first. Three independent 2048-wide norms as in F.hidden.
        x = bank[i].to(device).float().unflatten(-1, (len(LAYERS), WIDTH))
        out[j].copy_(F.layer_norm(x, (WIDTH,)).flatten(-2))
        del x
    return out
