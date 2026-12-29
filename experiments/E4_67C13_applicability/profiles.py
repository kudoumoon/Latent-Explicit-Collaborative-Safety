"""C13-F. Scorer only. Identical paths, two speed profiles. No release labels changed."""
import json
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from wms.smb_counterfactual import catalog
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, PINS, _checked
from experiments.E4_67C12_diagnosis.contrast import D3
from .oracle import T, TOL, surface, mesh, pose
from .physical_score import classify

RUN = '379a249e7ca1d1ca084ad261d13b2c288b6703f86716c512021fd757cc5847c8'


def progress():
    step = np.sin(np.pi*T)**2/(2.*np.pi)
    x = np.stack((T, T+step, T-step))
    require((x[:, 0] == 0.).all() and (x[:, -1] == 1.).all() and (np.diff(x) > 0).all()
            and np.allclose(1.-x[1, ::-1], x[2], rtol=0, atol=1e-14), 'profile symmetry')
    return x


def compute(c, angle, rate, tri, a):
    x = progress()
    delta = a[None, :, None]*x[:, None, :, None]-c
    if tri is None:
        gaps = np.linalg.norm(delta, axis=-1)-.48
    else:
        u, v = np.moveaxis(delta, -1, 0)
        ca, sa = np.cos(angle), np.sin(angle)
        z = np.stack((u*ca+v*sa, -u*sa+v*ca), axis=-1)
        gaps = surface.distance(tri, z.reshape(-1, 2)).reshape(3, 34, 121)-.2
    return gaps, (rate+np.array([1., 1.5, 1.5])[:, None]*np.linalg.norm(a, axis=1))/240.


def main(out, root, prep, folder, bridge):
    binary = surface.build(out)
    d1 = check(folder, RUN)
    records = json.loads(_checked(folder/'sources.json', d1['records']))
    require(digest(folder/'gaps.npz') == d1['data'] and digest(Path(__file__).with_name(
        'surface.cpp')) == d1['cpp'], 'D freeze')
    with np.load(folder/'gaps.npz', allow_pickle=False) as data:
        truth, errors = data['gap'], data['error']
    b = check(bridge, D3)
    info = _npz(bridge/'roster.npz', b['roster'], ('groups', 'donors', 'scenes', 'actions'))
    lookup = json.loads(_checked(prep/'private.json', check(prep, PINS['prep1'])['mapping']))
    rows = {r['trial']: r for r in catalog(root, 'dev')}
    base = root/'dynamic/counterfactual'
    g = np.full((90, 2, 2, 2, 34, 121), np.inf)  # h, actors, schedules, profiles, commands, time
    e = np.zeros(g.shape[:-1])
    for h, actions in enumerate(info['actions']):
        key = f'{231+h:03d}'
        row = rows.pop(lookup[key]['trial'])
        uid = row['group']
        rec = records[key]
        d = json.loads(_checked(base/'plans'/uid/'design.json', rec['plan']))
        require(d['id'] == uid and d['split'] == 'dev' and d['scene'] == row['scene'], 'F route')
        cfg = dict(mech=d['base_law'], param=d['arms_param'][row['arm']],
                   **{k: d[k] for k in ['p0', 'theta0', 'v0']})
        a = actions[:, [0, 2]]
        for j, spec in enumerate([d['actor1'], d['actor2']]):
            if spec is None:
                continue
            tri, radius, entry = mesh(base, spec)
            require(entry == rec['models'][j], 'model change')
            for k, mode in enumerate(['linear', 'scheduled']):
                p = pose(d['actor2_cfg'] if j else cfg, mode, radius)
                values, widths = compute(*p, tri, a)
                require(np.allclose(values[0], truth[h, j, k+1], atol=1e-10, rtol=0)
                        and np.allclose(widths[0], errors[h, j, k+1], atol=1e-12, rtol=0)
                        and (values[:, ~a.any(1)] == values[:1, ~a.any(1)]).all(),
                        'uniform reproduction and STOP')
                g[h, j, k], e[h, j, k] = values[1:], widths[1:]
        if h % 10 == 9:
            print(h+1, flush=True)
    groups = info['groups']
    require(not rows and (g[groups, :, 0] == g[groups[:, :1], :, 0]).all()
            and (g[groups, 1] == g[groups[:, :1], 1]).all(), 'matched controls')
    low, high = g.min(-1)-e-TOL, g.min(-1)+TOL
    states = classify(low.min(1), high.min(1))
    with (out/'profiles.npz').open('xb') as f:
        np.savez(f, g=g, error=e, actor=classify(low, high), states=states)
    dump(out/'done.json', dict(physical=RUN, roster=D3, prep=PINS['prep1'], binary=digest(binary),
                               data=digest(out/'profiles.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
