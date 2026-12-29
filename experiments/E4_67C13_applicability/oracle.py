"""C13-D1. Independent evaluator on dev-only actor models. No action labels."""
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, PINS, CAL, _checked
from . import surface

CLOCK = 'a2eb4a7575a3cb5806f241ca431ef87b267d5dd73c03d08070acaeee1e67d4be'
T = np.arange(121)/120.
TOL = 1.e-7  # numerical guard (metres), not an error proof
KINDS = ('frozen', 'linear', 'scheduled')


def rotate(q, theta):
    x, y = np.moveaxis(q, -1, 0)
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([x*c-y*s, x*s+y*c], -1)


def pose(cfg, mode, radius):
    """Future position, heading and upper bound on surface speed."""
    u, k, t0 = (float(cfg[f]) for f in ('v0', 'param', 'theta0'))
    law = cfg['mech']
    require(u > 0. and mode in KINDS, 'initial state')
    x, y, turn = u*T, T*0., T*0.
    bound = u
    if mode == 'frozen':
        x = 0.*T
        bound = 0.
    elif mode == 'scheduled':
        if law == 'accel_brake':
            t = np.minimum(T, -u/k) if k < -1.e-6 else T
            x = (u+.5*k*t)*t
            bound = u+max(0., k)
        elif law == 'curved_arc':
            if abs(k) >= 1.e-5:
                turn = T*(k*u)
                x, y = np.sin(turn)/k, 2*np.sin(turn/2)**2/k
                bound += abs(k*u)*radius
        elif law == 'reversal_patrol':
            require(k != 0., 'patrol frequency')
            x = u*T*np.sinc(k*T/np.pi)
        else:
            raise ValueError('unsupported motion law')
    return np.array(cfg['p0'])+rotate(np.stack([x, y], -1), t0), t0+turn, bound


def mesh(folder, spec):
    if spec['kind'] == 'humanoid':
        require(float(spec['radius']) == .28, 'humanoid envelope')
        return None, 0., dict(kind='disc')
    asset = spec['asset']
    require(spec['kind'] == 'rigid' and re.fullmatch('[a-zA-Z0-9_-]+', asset), 'mesh key')
    data = (folder/'models'/(asset+'.npy')).read_bytes()
    tri = np.load(io.BytesIO(data), allow_pickle=False).astype(np.float64)
    require(tri.shape == (spec['n_tri'], 3, 3) and np.isfinite(tri).all(), 'triangle export')
    v = tri.reshape(-1, 3)
    r = float(np.linalg.norm(v[:, :2], axis=1).max())
    require(np.allclose(np.ptp(v, axis=0), spec['size'], atol=1e-6, rtol=0.)
            and abs(v[:, 2].min()) < 1e-6 and abs(r-spec['radius']) < 1e-6, 'mesh dimensions')
    return tri, r, dict(kind='rigid', sha=hashlib.sha256(data).hexdigest(), faces=len(tri),
                        extents=np.ptp(v, axis=0).tolist(), radius=r)


def one_actor(folder, spec, cfg, a, action_ids, xyz):
    tri, radius, info = mesh(folder, spec)
    path = a[:, None, :]*T[:, None]
    speed = np.linalg.norm(a, axis=1)
    results, bands = [], []
    for mode in KINDS:
        center, hd, bound = pose(cfg, mode, radius)
        rel = rotate(path-center, -hd)
        if tri is None:
            gaps = np.linalg.norm(rel, axis=-1)-.48
        else:
            gaps = surface.distance(tri, rel.reshape(-1, 2)).reshape(len(a), len(T))-.2
        results.append(gaps)
        bands.append((bound+speed)/240.)
    # Exact point-to-mesh distance d at query time. If the rigidly transported
    # proxy is inside by >d, at least one material point on this mesh is inside.
    proxy = np.full((len(xyz), 4), np.nan)
    if tri is not None and len(xyz):
        v = rotate(xyz[:, :2]-center[0], -hd[0])
        d = surface.point_distance(tri, np.c_[v, xyz[:, 2]])
        h2 = np.maximum(abs(xyz[:, 2]-1.)-.3, 0.)**2
        for k, mode in enumerate(KINDS):
            c, angle, _ = pose(cfg, mode, radius)
            delta = rotate(v[:, None, :], angle)+c-path[action_ids]
            g = np.sqrt((delta**2).sum(-1)+h2[:, None])-.2
            proxy[:, k+1] = g.min(1)
        proxy[:, 0] = d
    return np.array(results), np.array(bands), proxy, info


def continuous(xyz, movement):
    movement = movement.astype(np.float64)
    a2 = (movement**2).sum(1)
    t = np.divide((movement*xyz[:, :2]).sum(1), a2, out=np.zeros_like(a2), where=a2 > 0.)
    v = xyz[:, :2]-movement*np.clip(t, 0., 1.)[:, None]
    return np.sqrt((v*v).sum(1)+np.maximum(abs(xyz[:, 2]-1.)-.3, 0.)**2)-.2


def align(geo, e):
    k, z = geo['K_rgb'], geo['depth_m'][-1]
    r, c = np.divmod(e[:, 3].astype(int), 80)
    u, v = 35+7*c, 3+6*r
    d = e[:, 4]
    require(np.array_equal(z[v, u], d) and (d > 0).all()
            and np.allclose(geo['camera_cv'][-1], np.eye(4), atol=1.e-6, rtol=0), 'A coordinates')
    return np.c_[(u-k[0, 2])*d/k[0, 0], d, 1.-(v-k[1, 2])*d/k[1, 1]]


def main(out, root, prep, clock):
    binary = surface.build(out)
    base = root/'dynamic/counterfactual'
    roster = {r['trial']: r for r in catalog(root, 'dev')}
    meta = check(prep, PINS['prep1'])
    lookup = json.loads(_checked(prep/'private.json', meta['mapping']))
    geo = json.loads(_checked(prep/'geo/index.json', meta['geo']))
    edges = _npz(clock/'intervals.npz', check(clock, CLOCK)['edges'], ('edges', 'contacts'))['edges']
    e = edges[edges[:, 2] == 48]
    receipt, reference = {}, {}
    field = np.full((90, 2, 3, 34, 121), np.inf)
    radius = np.zeros(field.shape[:-1])
    proxy = np.full((len(e), 2, 4), np.nan)
    kinds = np.zeros((90, 2), int)
    laws, speeds = [], []
    for h in range(90):
        key = f'{231+h:03d}'
        m = lookup[key]
        row = roster.pop(m['trial'])
        uid = row['group']
        raw = (base/'plans'/uid/'design.json').read_bytes()
        x = json.loads(raw)
        require(x['id'] == uid and x['scene'] == row['scene'] and x['split'] == m['split'] == 'dev'
                and x['mechanism'] == row['family'] and sorted(x['arms_param']) == list('ABC')
                and sorted(m['order']) == list(range(34)), 'plan matching')
        data = _npz(prep/'geo'/(key+'.npz'), geo[key], (*CAL, 'actions_m', 'depth_m'))
        served = data['actions_m'][np.argsort(m['order'])]
        verified_bank(uid, served)
        require(abs(x['L']-served[0, 2]) < 1.e-9, 'length registration')
        a = data['actions_m'][:, [0, 2]]
        mask = e[:, 0] == h
        xyz = align(data, e[mask])
        ids = e[mask, 1].astype(int)
        exact = continuous(xyz, a[ids])
        require(np.allclose(exact, e[mask, 9], rtol=0, atol=1.e-10), 'continuous static check')
        conf = dict(mech=x['base_law'], param=x['arms_param'][row['arm']],
                    **{k: x[k] for k in ['theta0', 'v0', 'p0']})
        configs = [(x['actor1'], conf)]
        require((x['actor2_cfg'] is None) == (x['actor2'] is None), 'actor count')
        if x['actor2_cfg'] is not None:
            configs.append((x['actor2'], x['actor2_cfg']))
        entries = []
        for j, (spec, cfg) in enumerate(configs):
            gap, err, pp, info = one_actor(base, spec, cfg, a, ids, xyz)
            require(np.isfinite(gap).all() and np.isfinite(err).all(), 'dynamic gap')
            if info['kind'] == 'rigid':
                delta = pp[:, 1]-exact
                require((delta >= -1.e-10).all() and (delta <= err[0, ids]+1.e-10).all(),
                        'static sampling bound')
            kinds[h, j] = 1 if info['kind'] == 'rigid' else 2
            field[h, j], radius[h, j], proxy[mask, j] = gap, err, pp
            entries.append(info)
        receipt[key] = dict(plan=hashlib.sha256(raw).hexdigest(), models=entries)
        laws.append(conf['mech'])
        speeds.append(conf['v0'])
        if uid in reference:
            i = reference[uid]
            require(receipt[key] == receipt[f'{i+231:03d}']
                    and np.array_equal(field[i, 0, :2], field[h, 0, :2])
                    and np.array_equal(field[i, 1], field[h, 1]), 'same current and velocity')
        else:
            reference[uid] = h
        if h % 10 == 9:
            print(h+1, flush=True)
    require(not roster and len(reference) == 30, 'dev completion')
    with (out/'gaps.npz').open('xb') as f:
        np.savez(f, gap=field, error=radius, proxy=proxy, edges=e, kinds=kinds,
                 laws=np.array(laws), speed=np.array(speeds))
    dump(out/'done.json', dict(clock=CLOCK, prep=PINS['prep1'], binary=digest(binary),
                               cpp=digest(Path(__file__).with_name('surface.cpp')),
                               records=dump(out/'sources.json', receipt), data=digest(out/'gaps.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
