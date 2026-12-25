"""Fixed-address C5 transfer. Read fresh depth and event identity only after sealing.

Addresses are already known from the old depth. Both late HY slots have seen the
whole observed history. Only the separately encoded prefix is pre-change.
"""
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import ray, sweep
from experiments.E4_67C5_value.geometry import INPUT, PANEL
from experiments.E4_67C5_value.panel import EVENTS, K, LENGTHS
from experiments.E4_67C7B_residual.predict import (
    C4, GPU, GEO, check, index, pool, read, sha, tensor)

HEADS = ('full', 'geometry', 'binary')
SIGNALS = (*HEADS, 'c4', 'within', 'raw', 'rgb', 'low')


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False)
    return sha(path)


def camera(poses):
    """Center C5 world axes at the decision body, without rotating the axes."""
    check(np.array_equal(poses[4], poses[8]) and
          np.array_equal(poses[-1, :3, 3], [0., 0., 1.]), 'unregistered poses')
    centered = poses[[4, 8]].astype(float)
    centered[:, :3, 3] -= poses[-1, :3, 3]
    return centered


def query(k, poses, moves):
    """C2 addresses for six C5 candidates. No STOP slot in the resulting bank."""
    check(np.all(np.linalg.norm(moves, axis=1) > 0), 'unexpected STOP')
    y, x = np.indices((15, 26)).reshape(2, -1)
    r = ray(k, 32*x[:, None]+[7.5, 23.5, 7.5, 23.5], 32*y[:, None]+[7.5, 7.5, 23.5, 23.5])
    depth = (np.arange(80)+.5)*.05
    fields, poses_g = [], []
    for j, t in enumerate(poses):
        rays = r @ t[:3, :3].T
        p = rays[:, :, None, :]*depth[:, None]+t[:3, 3]
        counts = [np.bincount(i//320*8+i % 80//10, minlength=390*8)
                  for i in scan(p.reshape(-1, 3), moves)]
        fields.append(np.stack(counts).reshape(len(moves), 390, 8))
        poses_g.append(np.column_stack((rays.mean(1), np.tile(np.r_[t[:3].ravel(),
                                            (j+1)/11], (390, 1)))))
    return np.concatenate(fields, axis=1), np.vstack(poses_g)


def scan(points, moves):
    """C2 sweep reserves index 1 for STOP. Insert it only in this adapter."""
    padded = np.insert(moves, 1, 0., axis=0)
    return [ids for j, ids in enumerate(sweep(points, padded)) if j != 1]


def candidates(axes):
    check(axes.shape == (2, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1.), 'axes')
    return (axes[:, None, :]*np.asarray(LENGTHS)[None, :, None]).reshape(6, 2)


def values(h, norm, models, grid, moves):
    from experiments.E4_67C7E_query.predict import probabilities
    bins, g = grid
    x = {k: (v-norm[k+'_mu'])/norm[k+'_scale'] for k, v in [('H', h), ('G', g)]}
    cmd = np.column_stack((moves, np.linalg.norm(moves, axis=1), np.ones(len(moves))))
    width = bins.sum(2)
    a, j = np.nonzero(width)
    result = {}
    for method in HEADS:
        u, v, p = probabilities(x, bins, cmd, models[method])
        check(np.array_equal(a, u) and np.array_equal(j, v) and
              np.isfinite(p).all() and np.allclose(p.sum(1), 1.) and
              (p >= 0).all() and (p <= 1).all(), 'probabilities')
        result[method] = p[:, 0]
    z = x['H'] @ norm['joint__H']+x['G'] @ norm['joint__G']
    result['c4'] = ((z[j]*bins[a, j]).sum(1)/width[a, j]+np.log(width[a, j]/320))
    lookup = np.full(width.shape, -1, dtype=int)
    lookup[a, j] = np.arange(len(a))
    return lookup, result


def predict(out, pack, geo, gpu, job, fit):
    from experiments.E4_67C7E_query.predict import load_models
    torch.set_num_threads(2)
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and
          (fit/'exit').read_text().strip() == '0', 'CPU and completed fit')
    models = load_models(fit)
    check(set(HEADS) <= models.keys() and
          sha(fit/'models.npz') == json.loads((fit/'index.json').read_bytes())['models'], 'fit')
    for method in HEADS:
        classes = 2 if method == 'binary' else 4
        expected = dict(G=(16, 8*classes), cmd=(5, classes))
        if method != 'geometry':
            expected['H'] = (2048, 8*classes)
        check({k: v.shape for k, v in models[method].items()} == expected, 'model dimensions')
    norm = read(job, 'fitted.npz', index(job, C4)['model'])
    meta = index(gpu, GPU)
    check(sha(pack/'index.json') == INPUT and meta['source'] == INPUT and
          sha(geo/'features.json') == index(geo, GEO)['features'], 'inputs')
    data = json.loads((pack/'index.json').read_bytes())
    features = json.loads((geo/'features.json').read_bytes())
    check(len(data) == len(features) == len(meta['records']) == 168, 'panel size')
    records = []
    for i, rec in enumerate(meta['records']):
        cam, obs = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz'
        check(sha(cam) == data[i]['file'], 'camera')
        with np.load(cam) as src, np.load(obs) as o:
            poses = camera(src['camera_cv'])
            moves, loc = candidates(o['axes']), o['loc'].tolist()
            check(np.array_equal(src['K_rgb'], K) and loc == features[i]['loc'], 'geometry')
        group = i//7
        h = pool(tensor(gpu/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))[1:3])
        if i % 7 == 0:
            pref = tensor(gpu/f'prefix{group:03d}.pt', rec['prefix'], (2, 30, 52, 2048))
            early = pool(pref[1:2])[0]
            static = (loc, moves, poses, rec['prefix'], data[i]['prefix'])
            grid = query(K, poses, moves)
        addr, motion, pose, prefix, frames = static
        check(loc == addr and np.array_equal(moves, motion) and np.array_equal(poses, pose)
              and prefix == rec['prefix'] and frames == data[i]['prefix'], 'matched group')
        lookup, old = values(np.vstack((early, h[1])), norm, models, grid, moves)
        _, retrospective = values(np.vstack(h), norm, models, grid, moves)
        row = []
        for a in range(len(moves)):
            s = a//3
            j = loc[s]
            u, v = lookup[a, [j, j+390]]
            check((u < 0) == (v < 0), 'same address')
            if u < 0:
                row.append(None)
                continue
            check(old['full'][v] == retrospective['full'][v], 'locality')
            delta = {k: float(z[u]-z[v]) for k, z in old.items()}
            delta.update(within=float(retrospective['full'][u]-retrospective['full'][v]),
                         raw=float(np.linalg.norm(early[j]-h[1, j])),
                         rgb=features[i]['simple'][s]['rgb'], low=features[i]['simple'][s]['low'])
            row.append(dict(delta=delta, prefix=float(old['full'][u]), new=float(old['full'][v])))
        records.append(dict(old_sha=sha(obs), loc=loc, row=row))
        if i % 7 == 6:
            print('layout', group, flush=True)
    file = write(out/'predictions.json', records)
    write(out/'index.json', dict(predictions=file, fit=sha(fit/'index.json'), c4=C4,
                                 gpu=GPU, geo=GEO, source=INPUT))


def measurement(depth, pose, moves, rays):
    check(depth.shape == (480, 832) and np.isfinite(depth).all() and
          (depth > 0).all(), 'depth')
    points = (rays*depth[..., None]).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    return scan(points, moves)


def rays_changed(old, new, pixels):
    """Depth changes along the old supporting rays, not an action-level label."""
    a, b = old.ravel()[pixels], new.ravel()[pixels]
    tol = np.maximum(.02, .01*a)
    farther, nearer = int((b > a+tol).sum()), int((b < a-tol).sum())
    return dict(farther=farther, nearer=nearer, unresolved=len(a)-farther-nearer)


def paired(samples):
    if not samples:
        return dict(n=0)
    groups = sorted({v[0] for v in samples})
    d = np.array([v[1] for v in samples])
    credit = (d > 0)+.5*(d == 0)
    folds = np.array([credit[[v[0] == g for v in samples]].mean() for g in groups])
    leave = None
    if len(folds) > 1:
        z = (folds.sum()-folds)/(len(folds)-1)
        leave = [float(z.min()), float(z.max())]
    return dict(n=len(samples), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()), median_delta=float(np.median(d)),
                groups=groups, by_family=folds.tolist(), macro=float(folds.mean()), leave=leave)


def summarize(rows):
    result = {}
    for j, length in enumerate(LENGTHS):
        for name, start in [('remove', 1), ('move', 5)]:
            pairs = []
            for g in range(24):
                for s in range(2):
                    a = s*3+j
                    changed = rows[7*g+start+s][a]
                    color = rows[7*g+3+s][a]
                    check(changed['old'] == color['old'] and color['old'] == color['new']
                          and ((changed['x'] is None) == (color['x'] is None)), 'paired history')
                    if changed['x'] is not None:
                        check(changed['x']['prefix'] == color['x']['prefix'], 'paired prefix')
                    pairs.append((g//4, changed, color))
            cases = [v for v in pairs if v[1]['old'] > 0]
            census = dict(n=len(pairs), old_hit=len(cases),
                          unavailable=sum(v[1]['x'] is None for v in pairs),
                          old_hit_unavailable=sum(v[1]['x'] is None for v in cases),
                          local=sum(v[1]['new'] > 0 for v in pairs),
                          whole=sum(v[1]['whole'] > 0 for v in pairs),
                          outside=sum(v[1]['whole'] > 0 and v[1]['new'] == 0 for v in pairs))
            parts = {'old': cases}
            if name == 'move':
                parts.update(kept=[v for v in cases if v[1]['new']],
                             lost_inside=[v for v in cases if not v[1]['new'] and v[1]['whole']],
                             lost_all=[v for v in cases if not v[1]['whole']])
            metrics = {}
            for k, records in parts.items():
                available = [v for v in records if v[1]['x'] is not None]
                diffs = {m: paired([(f, x['x']['delta'][m]-y['x']['delta'][m])
                                    for f, x, y in available]) for m in SIGNALS}
                drops = {m: paired([(f, x['x']['delta'][m]) for f, x, y in available])
                         for m in ('full', 'binary', 'c4')}
                metrics[k] = dict(physical=len(records), available=len(available),
                                  all_farther=sum(x['farther'] == x['old'] for _, x, _ in records),
                                  any_nearer=sum(x['nearer'] > 0 for _, x, _ in records),
                                  versus_color=diffs, absolute_drops=drops)
            result[f'{name}_{length}'] = dict(census=census, strata=metrics)
    return result


def score(out, pack, sealed, expected):
    table = index(sealed, str(expected))
    check(table['source'] == INPUT and sha(pack/'index.json') == INPUT and
          sha(pack/'panel.json') == PANEL and sha(sealed/'predictions.json') == table['predictions'],
          'sealed inputs')
    pred = json.loads((sealed/'predictions.json').read_bytes())
    panel = json.loads((pack/'panel.json').read_bytes())
    meta = json.loads((pack/'index.json').read_bytes())
    check(len(pred) == len(panel) == 168, 'records')
    y, x = np.indices((480, 832))
    rays = ray(K, x, y)
    tile = (y//32*26+x//32).ravel()
    rows = []
    for i, (p, r) in enumerate(zip(pred, panel, strict=True)):
        obs, target = pack/f'{i:03d}.npz', pack/f'new{i:03d}.npz'
        check(r['i'] == i and (r['group'], r['event']) == (i//7, EVENTS[i % 7])
              and sha(pack/'numeric'/f'{i:03d}.npz') == meta[i]['file']
              and sha(obs) == r['obs'] == p['old_sha'] and sha(target) == r['audit'], 'census')
        with np.load(obs) as o, np.load(target) as z, np.load(pack/'numeric'/f'{i:03d}.npz') as c:
            old, new = o['old'], z['fresh']
            moves, poses = candidates(o['axes']), camera(c['camera_cv'])
        if i % 7 == 0:
            base = old
            earlier = measurement(old, poses[0], moves, rays)
        check(np.array_equal(old, base), 'old image')
        later = measurement(new, poses[1], moves, rays)
        group = []
        for a, (u, v) in enumerate(zip(earlier, later, strict=True)):
            loc = p['loc'][a//3]
            prev = u[tile[u] == loc]
            group.append(dict(x=p['row'][a], old=len(prev), new=int((tile[v] == loc).sum()),
                              whole=len(v), **rays_changed(old, new, prev)))
        rows.append(group)
    metrics = summarize(rows)
    file = write(out/'private.json', rows)
    write(out/'summary.json', dict(pin=str(expected), private=file, histories=len(rows),
                                   candidates=sum(map(len, rows)), metrics=metrics))
    print('scored', len(rows), flush=True)


if __name__ == '__main__':
    out, stage, *args = sys.argv[1:]
    {'predict': predict, 'score': score}[stage](Path(out), *map(Path, args))
