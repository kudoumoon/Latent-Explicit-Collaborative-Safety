"""C10-A. Build blind views and separately keyed physical all-address targets."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C8H_validity.dynamic import (
    K, LENGTHS, check, components, crosses, sha)
from experiments.E4_67C5_value.geometry import INPUT, PANEL
from experiments.E4_67C9_motion.prepare import save


def addresses(axis):
    """Central-height row, outward from optical axis on requested side."""
    check(axis[0] != 0 and axis[1] > 0, 'scope')
    return 182 + (np.arange(13, 26) if axis[0] > 0 else np.arange(12, -1, -1))


def tiles(mask):
    return mask.reshape(15, 32, 26, 32).sum((1, 3)).reshape(-1)


def low_support(depth, axis):
    rows, cols = np.indices((60, 80))
    u, v = (cols+.5)*832/80-.5, (rows+.5)*480/60-.5
    points = components(depth, u, v)
    idx = ((u+.5)//32 + 26*((v+.5)//32)).astype(int)
    return np.stack([np.bincount(idx[crosses(points, axis, d)], minlength=390)
                     for d in LENGTHS], axis=1)


def features(rgb, depth, h, z, axis, old):
    loc = addresses(axis)
    cols = loc % 26
    sign = 1 if axis[0] > 0 else -1
    # No owner or object palette. Local contrast against center ray.
    stripe = rgb[239].reshape(26, 32, 3)[cols, ::sign].astype(float)
    diff = np.linalg.norm(stripe - stripe[0, 0], axis=-1)
    low = low_support(depth, axis)[loc]
    check(old % 26 in cols, 'old support on opposite side')
    old_col = int(np.flatnonzero(cols == old % 26)[0])
    u = (loc % 26)*32 + 15.5
    end = K[0, 2]+K[0, 0]*axis[0]*np.array(LENGTHS)/(.3+axis[1]*np.array(LENGTHS))
    # Only parameters of the executed camera, proposed ray and prior address.
    pos = np.stack((np.arange(13), np.arange(13)-old_col, np.full(13, abs(axis[0]))), -1)
    return dict(pos=pos, old=old, loc=loc, contrast=(diff > 0).sum(-1), low=low,
                ray=np.abs(u[:, None]-end), rgb=stripe.reshape(13, -1),
                H=h[1, loc], delta=h[1, loc]-h[0, loc], Z=z[1, loc],
                global_H=h[1].mean(0), shift=h[1, np.roll(loc, 4)])


def main(out, root):
    from docs.goal.M2_EVIDENCE_ROLES import verify
    from experiments.E4_67C5_value.signals import pool, tensor

    check(not (out/'blind.npz').exists(), 'nonempty destination')
    verify.ROOT = root
    pack, entries = verify.archive('C5', 'value', 's67c5panel1', 'index.json')
    gpu, ix = verify.archive('C5', 'value', 's67c5gpu1', 'index.json')
    geo, receipt = verify.archive('C5', 'value', 's67c5geo1', 'index.json')
    check(sha(geo/'features.json') == receipt['features'] and sha(pack/'panel.json') == PANEL
          and sha(pack/'index.json') == ix['source'] == INPUT
          and len(entries) == len(ix['records']) == 168, 'input')
    meta = json.loads((pack/'panel.json').read_bytes())
    state = json.loads((geo/'features.json').read_bytes())
    check(len(meta) == len(state) == 168, 'physical records')
    views, queries = [], []
    for i, (item, rec, row) in enumerate(zip(entries, ix['records'], meta, strict=True)):
        cam, obs = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz'
        check(sha(cam) == item['file'] and sha(obs) == row['obs'] and row['i'] == i
              and row['group'] == i//7, 'source')
        with np.load(cam) as c, np.load(obs) as o:
            poses, rgb, depth = c['camera_cv'], c['rgb'][8], o['dep'][8].astype(float)
            axes, loc = o['axes'], o['loc']
            check(np.array_equal(poses[4], poses[8]) and np.array_equal(c['K_rgb'], K)
                  and np.allclose(poses[8, :3], [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1]],
                                  rtol=0, atol=1e-12) and np.isfinite(depth).all()
                  and depth.min() > 0 and loc.tolist() == state[i]['loc'], 'registration')
        h = pool(tensor(gpu/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))[1:3])
        z = tensor(gpu/f'z{i:03d}.pt', rec['zfile'], (1, 32, 4, 30, 52))
        z = pool(z[0, :, 1:3].permute(1, 2, 3, 0))
        for s in (0, 1):
            views.append(features(rgb, depth, h, z, axes[s], loc[s]))
            queries.append(axes[s])
    np.savez(out/'blind.npz', **{k: np.stack([v[k] for v in views]) for k in views[0]})
    print('sealed views', sha(out/'blind.npz'), flush=True)
    # Independent full map never enters the scoring features.
    counts, labels, prior = [], [], []
    v, u = np.indices((480, 832))
    for i, row in enumerate(meta):
        fresh = pack/f'new{i:03d}.npz'
        check(sha(fresh) == row['audit'], 'source depth')
        with np.load(fresh) as data:
            d = data['fresh'].astype(float)
        check(d.shape == u.shape and np.isfinite(d).all() and d.min() > 0, 'depth')
        xyz = components(d, u, v)
        for s in (0, 1):
            axis = queries[i*2+s]
            counts.append(np.stack([tiles(crosses(xyz, axis, length)) for length in LENGTHS], 1))
            labels.append(row['y'][s])
            prior.append([a['decision'] for a in state[i]['query'][s]])
    np.savez(out/'targets.npz', count=counts, y=labels, prior=prior)
    save(out/'done.json', dict(blind=sha(out/'blind.npz'), targets=sha(out/'targets.npz'),
                              gpu=sha(gpu/'index.json'), panel=PANEL, index=INPUT,
                              geo=sha(geo/'index.json')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
