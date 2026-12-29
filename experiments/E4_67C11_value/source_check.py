"""C11-E0: enumerate complete frozen V3 rejection supports, then audit the pixels.

This file accesses verified numeric observations only. No removal mutates V3.
All-source checks are offline diagnostics. The source table does not implement
a free-space certificate, even when no V3 point supports a rejection.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import EPS, Body, distances, Observation, _frame
from . import v3_adapter as v3
from .intake import digest, dump, load, fingerprint
from .motion_votes import _addresses
from .ray_extract import CAL
from .replay import receipt

A0 = '4fd7ddcbdcca3fc2d83a6d087fe6cdc04799152cb04473f01a5108467639e5a6'
A1 = '6933ba2363d6e6f801d81674241035c14abdc4d82123ddb1c3be45c8cc5ba336'


def recheck(p, k, camera, depth):
    """Exactly one 3-by-3 terminal footprint per in-bounds point."""
    q = (p-camera[:3, 3]) @ np.linalg.inv(camera[:3, :3]).T
    z = q[:, 2]
    uv = np.rint(q[:, :2]*np.diag(k)[:2]/np.maximum(z[:, None], .05)+k[:2, 2]).astype(int)
    h, w = depth.shape
    inside = (z > .05) & ((uv >= 1) & (uv < [w-1, h-1])).all(1)
    valid = np.zeros(len(p), dtype=bool)
    centre = np.zeros_like(valid)
    deeper = np.zeros_like(valid)
    for j in np.flatnonzero(inside):
        u, v = uv[j]
        patch = depth[v-1:v+2, u-1:u+2]
        valid[j] = patch.min() > 0.
        centre[j] = patch[1, 1] > z[j]+.16
        deeper[j] = patch.min() > z[j]+.16
    require(not (deeper & ~(valid & centre)).any(), 'footprint')
    return dict(inside=inside, valid=valid, centre=centre, deeper=deeper, uv=uv)


def verify_codec(poses, clock, k, sub, state, points):
    """Re-evaluate the frozen low-resolution conflict rule at the last frame."""
    gl = poses[-1] @ v3.CV_GL
    gl[2, 3] = 1.
    obs = Observation(state.tick, float(clock[-1]), sub[-1], (sub[-1] > .05) & (sub[-1] < 100.),
                      k, gl, 1., 0., 'SMB-native-z-centres', True)
    _, project = _frame(obs, state.config)
    seen, valid, _, delta = project(points)
    require(state.config.conflict and not (valid & (delta > .03)).any(), 'coarse contradiction')
    return np.select([~seen, ~valid, delta < -.01], [0, 1, 2], default=3).astype(np.int8)


def support(state, paths, reference):
    """A retained witness is any V3 surface below its actual strict gap threshold."""
    points = state.surface['p']
    rows = np.empty((len(paths), len(points)), dtype=bool)
    top = np.zeros_like(rows)
    for j, (path, ref) in enumerate(zip(paths, reference, strict=True)):
        gaps = distances(points, path, Body.half)-Body.radius
        rows[j] = gaps < -EPS
        require(rows[j].any() == (ref['decision'] == 'REJECT'), 'frozen rejection')
        if rows[j].any():
            i = gaps.argmin()
            top[j, i] = True
            v = state.surface[i]
            require(gaps[i] == ref['gap'] and v['t'] == ref['source']['tick']
                    and v['pixel'] == ref['source']['pixel'], 'frozen witness identity')
    return rows, top


def collect(x, up, result):
    poses, paths = v3.horizontal(x, up)
    k, sub = v3.reduced(x['K_rgb'], x['depth_m'])
    state = v3._write(poses, x['t_s'], k, sub, 0, {})
    require(state.digest() == result['v3_log']['state'] and state.tick == 48, 'frozen state')
    paths[:, :, 2] = 1.
    old = state.surface['t'] < state.tick
    hit, top = support(state, paths, result['v3'])
    current = hit[:, ~old].any(1)
    used = old & hit.any(0)
    s = state.surface[used]
    tick, pixel, points = s['t'], s['pixel'], s['p']
    require(len(set(zip(tick, pixel))) == len(tick) and not s['error'].any(), 'duplicate or noisy')
    coarse = verify_codec(poses, x['t_s'], k, sub, state, points)
    fine = recheck(points, x['K_rgb'], poses[-1], x['depth_m'][-1])
    _, t, u, v = _addresses(None)
    numeric = dict(tick=tick, pixel=pixel, coarse=coarse, current=current,
                   top=top[:, used], hit=hit[:, used], actions=x['actions_m'], **fine)
    return numeric, dict(depth=x['depth_m'][t, u, v], **{k: x[k] for k in CAL})


def one(job):
    base, geo, out, i, entry, ref = job
    require(ref['name'] == f'{i:04d}.json' and digest(geo/ref['name']) == ref['sha'],
            'A1 result')
    r = json.loads((geo/ref['name']).read_bytes())
    require(r['input_sha'] == ref['input_sha'] == entry['sha'], 'A1 input')
    x = load(base, entry)
    v3._check(x, 'counterfactual', True)
    q, old = collect(x, entry['calibration']['up'], r)
    name = f'{i:04d}.npz'
    with (out/name).open('xb') as f:
        np.savez(f, **q)
    with (out/'offline'/name).open('xb') as f:
        np.savez(f, **old)
    return dict(index=i, name=name, private=digest(out/name), offline=digest(out/'offline'/name),
                last=fingerprint({'last': x['depth_m'][-1]}), trial=entry['trial'])


def main(out, base, geo):
    require(digest(base/'done.json') == A0 and digest(geo/'done.json') == A1
            and json.loads((geo/'done.json').read_bytes())['parent'] == A0, 'A0 and A1 seals')
    jobs = [(base, geo, out, i, a, b) for i, (a, b) in
            enumerate(zip(receipt(base), receipt(geo), strict=True)) if a['protocol'] == 'counterfactual']
    require(len(jobs) == 90, 'counterfactual coverage')
    (out/'offline').mkdir()
    rows, count = [], Counter()
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            require(digest(out/row['name']) == row['private'], 'source archive')
            with np.load(out/row['name'], allow_pickle=False) as f:
                x = dict(f)
            count.update(dict(rejected=int((x['current'] | x['hit'].any(1)).sum()),
                              old_sources=len(x['tick']), old_first=int(x['top'].sum())))
            if len(rows) % 10 == 0:
                print('E0', len(rows), flush=True)
    dump(out/'done.json', dict(parent=[A0, A1], index=dump(out/'private.json', rows),
                               summary=dump(out/'summary.json', dict(histories=len(rows), **count))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
