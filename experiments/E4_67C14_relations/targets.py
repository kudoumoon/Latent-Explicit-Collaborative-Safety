"""C14-A. Offline rigid motion teaching targets, never online input."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from experiments.E4_67C13_applicability import historic as h, oracle as o

G2 = '314e69923cd6134a5872324f8c9f267ef300b909690ada0c274928b4ff6b6b86'
FIELDS = ('targets', 'role', 'proof', 'distance', 'kinds', 'gap', 'valid', 'triad', 'velocity')


def foreground(depth):
    """0 no corroboration, 1 one farther peer, 2 two farther peers, -1 missing."""
    valid = (depth > 0.).all(0)
    n = (depth[:, None]+.16 < depth[None, :]).sum(1)
    return np.where(valid, n, -1).astype(np.int8)


def displacements(x, t, cfg, radius):
    base, angle = h.past(cfg, t)
    local = o.rotate(x-base, -angle)
    path, hd, _ = o.pose(cfg, 'scheduled', radius)
    return o.rotate(local[:, None], hd[::30])+path[::30]-x[:, None]


def scope(mask, uid, scene):
    ix = mask.reshape(len(mask), -1).any(1)
    return dict(n=int(mask.sum()), histories=int(ix.sum()), groups=len(set(uid[ix])),
                scenes=len(set(scene[ix])))


def split_table(out, root, prep, ref, split, begin, archive):
    mapping = json.loads(h._checked(prep/'private.json', ref['mapping']))
    geo = json.loads(h._checked(prep/'geo/index.json', ref['geo']))
    rows = {r['trial']: r for r in catalog(root, split)}
    n, m = len(rows), h.mv.COUNT
    targets = np.full((n, m, 5, 2), np.nan)
    distance = np.full((n, 2, m), np.inf)
    kinds = np.zeros((n, 2), int)
    gap = np.full((n, 2, 34), np.inf)
    velocity = np.full((n, 2, 2), np.nan)
    proof = np.zeros((n, 2, 34, m), bool)
    depth = np.empty((n, m))
    groups, sources, scenes, cameras = {}, {}, [], []
    _, tick, v, u = h.mv._addresses(None)
    base = root/'dynamic/counterfactual'
    for i in range(n):
        key = f'{i+begin:03d}'
        info = mapping[key]
        row = rows.pop(info['trial'])
        uid = row['group']
        groups.setdefault(uid, []).append(i)
        scenes.append(row['scene'])
        plan = base/'plans'/uid/'design.json'
        d = json.loads(plan.read_bytes())
        require(d['id'] == uid and d['split'] == split == info['split']
                and d['scene'] == row['scene'] and d['mechanism'] == row['family'],
                'design')
        x = h._npz(prep/'geo'/(key+'.npz'), geo[key], (*h.CAL, 'actions_m', 'depth_m'))
        verified_bank(uid, x['actions_m'][np.argsort(info['order'])])
        cameras.append([x[k] for k in (*h.CAL, 'actions_m')])
        depth[i] = x['depth_m'][tick, v, u]
        raw, valid, time = h.sample(x)
        xyz = np.c_[raw[:, 0], raw[:, 2], 1.-raw[:, 1]]
        actions = x['actions_m'][:, [0, 2]]
        conf = dict(mech=d['base_law'], param=d['arms_param'][row['arm']],
                    **{k: d[k] for k in ['theta0', 'v0', 'p0']})
        rec = dict(plan=h.digest(plan), models=[])
        for j, cfg in enumerate((conf, d['actor2_cfg'])):
            spec = d[f'actor{1+j}']
            require((spec is None) == (cfg is None), 'role')
            if spec is None:
                continue
            tri, radius, item = o.mesh(base, spec)
            rec['models'].append(item)
            centre, angle, _ = o.pose(cfg, 'scheduled', radius)
            velocity[i, j] = o.rotate(np.array([float(cfg['v0']), 0.]), float(cfg['theta0']))
            trial = o.rotate(actions[:, None]*o.T[:, None]-centre, -angle)
            if tri is None:
                kinds[i, j] = 2
                upper = np.linalg.norm(trial, axis=-1)-.48
            else:
                kinds[i, j] = 1
                upper = h.surface.distance(tri, trial.reshape(-1, 2)).reshape(34, 121)-.2
                distance[i, j], proof[i, j] = h.verify(tri, radius, cfg, actions, xyz,
                                                       valid, time, upper)
                near = distance[i, j] <= .01
                targets[i, near] = displacements(xyz[near, :2], time[near], cfg, radius)
            gap[i, j] = upper.min(-1)
        sources[key] = rec
        if i % 25 == 24:
            print(split, i+1, flush=True)

    valid = depth > 0.
    triad = np.empty_like(depth, dtype=np.int8)
    uid = np.empty(n, int)
    scenes = np.array(scenes)
    for ii, group in enumerate(groups.values()):
        require(len(group) == 3 and len(set(scenes[group])) == 1 and all(
            np.array_equal(a, b) for k in group for a, b in zip(cameras[k], cameras[group[0]])),
            'camera alignment')
        uid[group] = ii
        triad[group] = foreground(depth[group])
    require(not rows and not (proof & ~valid[:, None, None]).any(), 'completeness')
    if archive is not None:
        require(np.array_equal(valid, archive['valid'])
                and np.array_equal(np.packbits(proof, axis=-1), archive['mask'])
                and np.array_equal(distance, archive['distance']), 'G2 replication')
    close = distance <= .01
    unique = close.sum(1) == 1
    role = np.where(unique, close.argmax(1), -1).astype(np.int8)
    targets[~unique] = np.nan
    require(np.isfinite(targets[unique]).all(), 'displacements')
    cert = (proof & close[:, :, None] & unique[:, None, None]).any(1)
    full = proof.any((1, 3))
    require(not (full & (gap.min(1) >= -.001)).any(), 'gap')
    mask = dict(grid=full, near=cert.any(-1), proxies=unique, invalid=~valid,
                double=close.all(1), loose=triad >= 1, strict=triad == 2,
                loose_primary=(role == 0) & (triad >= 1), strict_primary=(role == 0) & (triad == 2),
                loose_without_near=(triad >= 1) & ~unique, near_without_loose=unique & (triad < 1),
                primary=role == 0, secondary=role == 1, disc=(kinds == 2).any(1),
                strict_cert=(cert & (triad == 2)[:, None]).any(-1),
                loose_cert=(cert & (triad >= 1)[:, None]).any(-1))
    file = out/(split+'.npz')
    with file.open('xb') as f:
        np.savez(f, targets=targets, role=role, distance=distance, kinds=kinds, gap=gap,
                 velocity=velocity, proof=np.packbits(cert, axis=-1), valid=valid, triad=triad)
    meta = dict(data=h.digest(file), inputs=h.dump(out/(split+'_sources.json'), sources))
    return meta, {k: scope(v, uid, scenes) for k, v in mask.items()}, set(scenes)


def main(out, root, prep, old):
    binary = h.surface.build(out)
    ref = h.check(prep, h.PINS['prep1'])
    archive = h._npz(old/'registered.npz', h.check(old, G2)['data'], ('mask', 'valid', 'distance'))
    tr, a, train = split_table(out, root, prep, ref, 'train', 0, None)
    dv, b, dev = split_table(out, root, prep, ref, 'dev', 231, archive)
    require(not (train & dev) and len(train) == 61 and len(dev) == 22, 'scene isolation')
    summary = dict(train=a, dev=b, shared_scenes=0)
    h.dump(out/'done.json', dict(train=tr, dev=dv, binary=h.digest(binary), prep=h.PINS['prep1'],
                                archive=G2, summary=h.dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
