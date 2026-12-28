"""C16-C. Read-only geometry and history controls. No reference tables."""
import json

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value import panels
from experiments.E4_67C11_value.paired_check import _calibration
from experiments.E4_67C11_value.ray_extract import _checked, _npz, CAL
from experiments.E4_67C11_value.replay import receipt

BOUNDS = 'b31f2e9d1e699a0a9a69678a8c94325d475f95c85e65300aaad6bd2b3a19b164'
TILE = 12


def load_inputs(prep, base, geometry, bounds, actions):
    meta = panels.check(prep, panels.PINS['prep1'])
    mapping = json.loads(_checked(prep/'private.json', meta['mapping']))
    geo = json.loads(_checked(prep/'geo/index.json', meta['geo']))
    panels.check(base, panels.A0)
    records = receipt(base)
    by_id = {r['trial']: j for j, r in enumerate(records)}
    require(len(records) == len(by_id) == 482, 'input identity')
    reads = []
    for folder, pin, mode in [(geometry, panels.A1, 'geometry'), (bounds, BOUNDS, 'bounds')]:
        m = panels.check(folder, pin)
        require(m['parent'] == panels.A0 and m['mode'] == mode, 'blind replay')
        reads.append((folder, receipt(folder)))
    for i, act in enumerate(actions):
        key = f'{231+i:03d}'
        e = mapping[key]
        order = e['order']
        idx = by_id[e['trial']]
        require(records[idx]['protocol'] == 'counterfactual' and e['split'] == 'dev'
                and sorted(order) == list(range(34)), 'registration')
        pair = []
        for folder, entries in reads:
            entry = entries[idx]
            data = json.loads(_checked(folder/entry['name'], entry['sha']))
            require(data['input_sha'] == entry['input_sha'] == records[idx]['sha'], 'blind inputs')
            pair.append(data)
        g, b = pair
        v = [g['v3'][j] for j in order]
        ext = [b['bounds'][j]['extra'] for j in order]
        start = b['bounds_log']['start']
        require(all(not x['unsupported'] and x['required'] == start['cells'] + a['cells']
                    for a, x in zip(ext, v)) and start['union']['clear'] < start['cells'],
                'missing start or geometry mismatch')
        reject = np.array([x['decision'] == 'REJECT' for x in v])
        require(all(x['decision'] in ('UNKNOWN', 'REJECT') for x in v), 'frozen V3')
        ticket = np.array([a['cells'] > 0 and a['union']['clear'] == a['cells'] for a in ext])
        x = _npz(prep/'geo'/(key+'.npz'), geo[key], (*CAL, 'depth_m', 'actions_m'))
        k, _, _ = _calibration(*(x[name] for name in CAL))
        depth = x['depth_m'][-1]
        require(np.array_equal(act, x['actions_m']) and depth.shape == (360, 624)
                and np.isfinite(depth).all() and (depth >= 0).all()
                and (abs(act[:, 1]) < 1.e-6).all(), 'current RGB-D registration')
        yield reject, ticket, k, depth


def project(k, xyz, ok):
    """Return indices in the observed 30 x 52 lattice. -1 indicates no opportunity."""
    z = xyz[..., 2]
    u, v = [np.rint(k[j, j]*xyz[..., j]/np.maximum(z, .05)+k[j, 2]).astype(int)
            for j in (0, 1)]
    view = ok & (z > .05) & (u >= 0) & (u < 624) & (v >= 0) & (v < 360)
    return np.where(view, (v//TILE)*52+u//TILE, -1)


def sweep(k, depth, actions):
    """Offline bank of independent per-tile verifications in the *current* frame.

    Only evaluate after selections have been committed. The exhaustive branch is
    a strong explicit ceiling on the static test, not charged to a budgeted pass.
    """
    v, u = np.nonzero((depth > .05) & (depth < 100.))
    d = depth[v, u].astype(float)
    x, y = [(w-k[j, 2])*d/k[j, j] for j, w in enumerate((u, v))]
    keep = abs(y) < Body.half+Body.radius
    bank = np.zeros((len(actions), 30*52), dtype=bool)
    tile = ((v//TILE)*52+u//TILE)[keep]
    x, y, d = x[keep], y[keep], d[keep]
    vert = np.maximum(abs(y)-Body.half, 0.)**2
    for i, (a, _, b) in enumerate(actions):
        if a*a+b*b == 0:
            continue
        t = np.clip((x*a+d*b)/(a*a+b*b), 0., 1.)
        hit = (x-t*a)**2+(d-t*b)**2+vert < (Body.radius-EPS)**2
        bank[i, tile[hit]] = True
    return bank
