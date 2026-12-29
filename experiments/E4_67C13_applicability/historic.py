"""C13-G2. Bound model-surface penetration from a historical depth address."""
from pathlib import Path
import json
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog
from .nominate import sample, PINS, CAL, check, _npz, _checked, digest, dump, mv
from .oracle import T, TOL, pose, rotate, mesh, surface
from .profiles import RUN


def past(cfg, t):
    """Upstream piecewise curves at observed times t<=0. Do not extrapolate by future law."""
    u, k, t0 = (float(cfg[f]) for f in ('v0', 'param', 'theta0'))
    require((t <= 0.).all() and (t >= -2.000001).all(), 'old clock')
    x, y, dr = u*t, t*0., t*0.
    if cfg['mech'] == 'accel_brake':
        if k > 1.e-6 and u/k < 1.:
            r = np.maximum(t, -u/k)
            x = (u+.5*k*r)*r
        else:
            r = np.maximum(t, -1.)
            x = (u+.5*k*r)*r+(t-r)*(u-k)
    elif cfg['mech'] == 'curved_arc':
        if abs(k) >= 1.e-5:
            dr = u*k*t
            x, y = np.sin(dr)/k, 2.*np.sin(dr/2)**2/k
    elif cfg['mech'] == 'reversal_patrol':
        require(k != 0., 'frequency')
        x = u*t*np.sinc(k*t/np.pi)
    else:
        raise ValueError('unregistered motion')
    return rotate(np.stack((x, y), -1), t0)+cfg['p0'], t0+dr


def certify(local, distance, centres, actions, upper):
    """centres: [action, time, xy] in the moving actor frame. Only valid points supplied."""
    result = np.zeros((len(actions), len(local)), bool)
    h = np.maximum(abs(local[:, 2]-1.)-.3, 0.)
    possible = np.flatnonzero(h+distance+TOL < .199)
    for j in range(0, len(possible), 256):
        ids = possible[j:j+256]
        p, q = local[ids, :2].T
        delta = ((centres[..., 0, None]-p)**2+(centres[..., 1, None]-q)**2)
        implied = np.sqrt(delta+h[ids]**2)+distance[ids]-.20
        require((upper[..., None] <= implied+TOL).all(), 'same-node inequality')
        minimum = np.sqrt(delta.min(1)+h[ids]**2)
        result[:, ids] = minimum+distance[ids]+TOL < .199
    return result


def verify(tri, radius, cfg, actions, xyz, valid, t, upper):
    old, angle = past(cfg, t)
    p, hd, _ = pose(cfg, 'scheduled', radius)
    trial = rotate(T[:, None]*actions[:, None]-p, -hd)
    local = np.c_[rotate(xyz[:, :2]-old, -angle), xyz[:, 2]]
    # Points outside the expanded bounding cylinder cannot pass the certificate.
    use = valid & (np.linalg.norm(local[:, :2], axis=1) <= radius+.2) & (abs(local[:, 2]-1.) < .5)
    d = np.full(len(local), np.inf)
    d[use] = surface.point_distance(tri, local[use])
    return d, certify(local, d, trial, actions, upper)


def main(out, root, prep, actor):
    binary = surface.build(out)
    meta = check(actor, RUN)
    require(digest(actor/'gaps.npz') == meta['data'], 'D1 gap registration')
    with np.load(actor/'gaps.npz', allow_pickle=False) as f:
        upper = f['gap'][:, :, 2]
    info = json.loads(_checked(actor/'sources.json', meta['records']))
    ref = check(prep, PINS['prep1'])
    pins = json.loads(_checked(prep/'geo/index.json', ref['geo']))
    mapping = json.loads(_checked(prep/'private.json', ref['mapping']))
    rows = {r['trial']: r for r in catalog(root, 'dev')}
    base = root/'dynamic/counterfactual'
    proof = np.zeros((90, 2, 34, mv.COUNT), bool)
    dist = np.full((90, 2, mv.COUNT), np.inf)
    ok = np.zeros((90, mv.COUNT), bool)
    for h in range(90):
        key = f'{231+h:03d}'
        row = rows.pop(mapping[key]['trial'])
        uid = row['group']
        rec = info[key]
        d = json.loads(_checked(base/'plans'/uid/'design.json', rec['plan']))
        require(d['id'] == uid and d['split'] == 'dev' and d['scene'] == row['scene'], 'G route')
        x = _npz(prep/'geo'/(key+'.npz'), pins[key], (*CAL, 'actions_m', 'depth_m'))
        a = x['actions_m'][:, [0, 2]]
        raw, valid, time = sample(x)
        ok[h] = valid
        xyz = np.c_[raw[:, 0], raw[:, 2], 1.-raw[:, 1]]
        cfg = dict(mech=d['base_law'], param=d['arms_param'][row['arm']],
                   **{k: d[k] for k in ['p0', 'theta0', 'v0']})
        for j, spec in enumerate([d['actor1'], d['actor2']]):
            if spec is None:
                continue
            tri, radius, entry = mesh(base, spec)
            require(entry == rec['models'][j], 'asset version')
            if tri is not None:
                dist[h, j], proof[h, j] = verify(tri, radius, d['actor2_cfg'] if j else cfg,
                                                a, xyz, valid, time, upper[h, j])
        if h % 10 == 9:
            print(h+1, flush=True)
    require(not rows and not (proof & ~ok[:, None, None]).any(), 'coverage')
    with (out/'registered.npz').open('xb') as f:
        np.savez(f, mask=np.packbits(proof, axis=-1), distance=dist, valid=ok)
    dump(out/'done.json', dict(actor=RUN, prep=PINS['prep1'], binary=digest(binary),
                               data=digest(out/'registered.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
