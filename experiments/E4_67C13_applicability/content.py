"""C13-B. Query the frozen B4 appearance/delta vectors before camera fusion.

Use admission(prep, pilot, full) from C11 for the authenticated job list.
Call load_weights(writer) once per CPU worker and extract(job, nets, actions)
once per history. The expected actions come from the aligned geometry input.
"""
import io
import json

import numpy as np

from experiments.E4_67C11_value.ray import (
    COLS, HEIGHT, ROWS, TILE, WIDTH, addresses, angular_depth)
from experiments.E4_67C11_value.ray_extract import (
    CAL, PINS, _canonical, _checked, _npz, _state, admission)
from wms.safemove import require


SEEDS = (1051, 2027)
CHANNELS = {'H': 2048, 'Z': 32, 'rgb': 864}
BLOCKS = {'position': 144}
BLOCKS.update({f'{m}_{s}': 576 for m in (*CHANNELS, 'shift_H', 'global_H') for s in SEEDS})


def load_weights(writer):
    """Authenticate just the six B4 models needed here. No scores or plans."""
    import torch
    from experiments.E4_67C10_evidence.write_fit import Writer
    from experiments.E4_67C11_value.pair_run import B3, B4

    meta = json.loads(_checked(writer/'done.json', B4))
    require((writer/'exit').read_text().strip() == '0' and meta['inputs'] == PINS
            and meta['source'] == B3 and meta['seeds'] == list(SEEDS)
            and meta['steps'] == 5, 'C13 B4 provenance')
    nets = {}
    with torch.random.fork_rng(devices=[]):
        for mode, channels in CHANNELS.items():
            for seed in SEEDS:
                name = f'{mode}_{seed}'
                blob = _checked(writer/(name+'.pt'), meta['weights'][name]['params'])
                state = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
                require(all(t.dtype == torch.float64 and torch.isfinite(t).all().item()
                            for t in state.values()), 'C13 B4 weights '+name)
                net = Writer(channels).double()
                net.load_state_dict(state, strict=True)
                nets[name] = net.eval().requires_grad_(False)
    return nets


def _maps(nets, packet):
    """One pass per model on the observed prefix, independent of all actions."""
    import torch
    from experiments.E4_67C10_evidence.field import normalize, rgb_visual

    maps = {}
    with torch.inference_mode():
        for mode in CHANNELS:
            raw = packet[mode]
            require(raw.device.type == 'cpu', 'C13 CPU inputs')
            visual = normalize(rgb_visual(raw) if mode == 'rgb' else raw)
            for seed in SEEDS:
                name = f'{mode}_{seed}'
                code = nets[name].encode(visual, mode).reshape(12, ROWS, COLS, 16).numpy()
                require(code.dtype == np.float64 and np.isfinite(code).all(), 'C13 '+name)
                maps[name] = code
                # Both projections and the same-cell temporal differences are
                # linear, so averaging or shifting commutes with encode after
                # per-token normalization. Keep the *local* H weights fixed.
                if mode == 'H':
                    maps['shift_'+name] = np.roll(code, COLS//2, axis=2)
                    mean = code.mean((1, 2), keepdims=True)
                    maps['global_'+name] = np.broadcast_to(mean, code.shape)
            del visual
    return maps


def _pool(values):
    """Two arrival halves x nine velocities x two history halves x channels."""
    x = values.reshape(len(values), 2, 2, 9, 2, 6, values.shape[-1])
    return x.mean(axis=5).mean(axis=2).reshape(len(values), -1)


def _query(rays, maps):
    """Read only in-frustum cells. Missing entries count in the denominator."""
    seen = rays.visible[..., :12]
    row, col, z = (v[..., :12] for v in (rays.row, rays.col, rays.z))
    pos = np.stack((seen, (col+.5)/WIDTH, (row+.5)/HEIGHT, angular_depth(z)), axis=-1)
    out = {'position': _pool(np.where(seen[..., None], pos, 0.))}
    tick = np.nonzero(seen)[-1]
    y, x = row[seen]//TILE, col[seen]//TILE
    values = np.zeros((*seen.shape, 16), dtype=np.float64)
    for name, code in maps.items():
        values[seen] = code[tick, y, x]
        out[name] = _pool(values)
    return out


def extract(job, nets, actions):
    """Return independent C9 canonical FP64 blocks, each with 34 action rows."""
    import torch

    path = job.key+'.npz'
    vision = _npz(job.prep/'vision'/path, job.vision, (*CAL, 'rgb'))
    rgb = vision.pop('rgb')
    require(rgb.dtype == np.uint8 and rgb.shape == (49, HEIGHT, WIDTH, 3), 'C13 RGB')
    _canonical(actions)
    # Authenticate the whole geometry file, but never decode its depth array.
    with np.load(io.BytesIO(_checked(job.prep/'geo'/path, job.geo)), allow_pickle=False) as g:
        require(sorted(g.files) == sorted((*CAL, 'actions_m', 'depth_m'))
                and all(np.array_equal(vision[k], g[k]) for k in CAL)
                and np.array_equal(actions, g['actions_m']), 'C13 alignment '+job.key)
    packet = _state(job, vision['K_rgb'])
    packet['rgb'] = torch.from_numpy(rgb)
    maps = _maps(nets, packet)
    out = _query(addresses(**vision, actions_m=actions), maps)
    require(out.keys() == BLOCKS.keys() and all(
        out[k].shape == (34, d) and out[k].dtype == np.float64 and np.isfinite(out[k]).all()
        for k, d in BLOCKS.items()), 'C13 content schema')
    for idx in (slice(None, None, -1), slice(17, 18)):
        other = _query(addresses(**vision, actions_m=actions[idx]), maps)
        require(all(np.array_equal(out[k][idx], other[k]) for k in out),
                'C13 candidate dependence '+job.key)
    return out
