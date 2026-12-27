"""C14-K. Bound the distance to candidate axes for nearest surface projections."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C13_applicability import historic as h, oracle as o
from . import targets, transport, dense, overlap

J = 'e9f00ec64666ee4a93bdbc8e601f092177ed6cd7721668c6893748434b8f2434'


def interval(local, d, axes, ref):
    """Bounds on the minimum over valid proxy pixels and synchronous nodes."""
    lower = np.full(len(axes), np.inf)
    upper = lower.copy()
    require(d.shape == (len(local),) and ((d >= 0) & (d <= .01)).all(), 'radius')
    for start in range(0, len(local), 256):
        take = slice(start, start+256)
        x, y, z = local[take].T
        gap = np.sqrt((axes[..., 0, None]-x)**2+(axes[..., 1, None]-y)**2
                      + np.maximum(abs(z-1.)-.3, 0.)**2)
        near = gap.min(1)
        proof = near+d[take]+o.TOL < .199
        require(np.array_equal(proof, ref[:, take]), 'certificate replay')
        lower = np.minimum(lower, np.maximum(near-d[take], 0.).min(1))
        upper = np.minimum(upper, (near+d[take]).min(1))
    return np.stack((lower, upper), axis=-1)


def categories(bounds):
    lo, hi = bounds.T
    require(not np.isnan(bounds).any() and (lo <= hi).all()
            and np.array_equal(np.isfinite(lo), np.isfinite(hi)), 'interval')
    cert = hi+o.TOL < .199
    excluded = np.isfinite(lo) & (lo-o.TOL >= .199)
    return dict(certified=cert, excluded=excluded, unresolved=np.isfinite(lo) & ~(cert | excluded),
                unavailable=~np.isfinite(lo))


def report(bounds, exact):
    masks = categories(bounds)
    result = {}
    for key, mask in masks.items():
        stat = dict(n=int(mask.sum()))
        if mask.any():
            for name, values in (('mesh', exact), ('lower', bounds[:, 0]), ('upper', bounds[:, 1])):
                if np.isfinite(values[mask]).all():
                    stat[name] = [float(fn(values[mask])) for fn in (np.min, np.median, np.max)]
        result[key] = stat
    return result


def scan(x, models, cfg, acts, checks):
    k, pose, _ = _calibration(*(x[key] for key in h.CAL))
    tri, radius, centres, angles = models[1]
    p, angle, _ = o.pose(cfg, 'scheduled', radius)
    axes = o.rotate(acts[:, None]*o.T[:, None]-p, -angle)
    mesh = h.surface.distance(tri, axes.reshape(-1, 2)).reshape(len(acts), 121)
    require(np.allclose(mesh.min(1)-.2, checks['gap'], rtol=0, atol=1.e-12)
            and (mesh.min(1) < .199).all(), 'mesh reference')
    v, u = np.indices((dense.HEIGHT, dense.WIDTH)).reshape(2, -1)
    result = []
    for t in range(49):
        depth = x['depth_m'][t].ravel().astype(float)
        raw = _xyz(k, pose, t, v, u, depth)
        pixels, d, proof, double = dense.frame(raw, depth > 0., t, models, axes, acts, mesh-.2)
        require(np.array_equal(checks['counts'][t], [(depth > 0.).sum(), len(pixels), len(double)])
                and np.array_equal(proof.sum(1), checks['hits'][:, t]), 'J count')
        first = np.full(len(acts), -1, int)
        for row in np.flatnonzero(proof.any(1)):
            first[row] = pixels[proof[row].argmax()]
        require(np.array_equal(first, checks['first'][:, t]), 'first pixel')
        xy = o.rotate(raw[pixels][:, [0, 2]]-centres[t], -angles[t])
        result.append(interval(np.c_[xy, 1.-raw[pixels, 1]], d, axes, proof))
    return np.stack(result, axis=1), mesh.min(1)


def main(out, root, prep, target, joined, source):
    jm = h.check(source, J)
    require(jm['overlap'] == dense.H_PIN and jm['target'] == transport.A
            and jm['prep'] == h.PINS['prep1'], 'inputs')
    s = overlap.private(source, jm, ['dev', 'history', 'action', 'control', 'counts', 'hits', 'first'])
    a = h.check(target, transport.A)['dev']
    raw = h._npz(target/'dev.npz', a['data'], targets.FIELDS)
    join = overlap.private(joined, h.check(joined, dense.H_PIN),
                           ['moving', 'surface', 'names', 'witness'])
    use, yes = dense.select(join, raw)
    hist, act = np.nonzero(use)
    require(np.array_equal(hist, s['dev'][s['history']]) and np.array_equal(act, s['action'])
            and np.array_equal(yes[use], s['control']), 'J cohort')
    meta = h.check(prep, jm['prep'])
    src = json.loads(h._checked(target/'dev_sources.json', a['inputs']))
    mapping = json.loads(h._checked(prep/'private.json', meta['mapping']))
    geo = json.loads(h._checked(prep/'geo/index.json', meta['geo']))
    rows = {r['trial']: r for r in catalog(root, 'dev')}
    base = root/'dynamic/counterfactual'
    binary = h.surface.build(out)
    require(h.digest(binary) == jm['binary'], 'J mesh kernel')
    bound = np.empty((len(act), 49, 2))
    exact = np.empty(len(act))
    for j, i in enumerate(s['dev']):
        key = f'{231+i:03d}'
        rec, entry = src[key], mapping[key]
        row = rows.pop(entry['trial'])
        uid = row['group']
        plan = json.loads(h._checked(base/'plans'/uid/'design.json', rec['plan']))
        require(plan['id'] == uid and plan['split'] == entry['split'] == 'dev'
                and row['scene'] == plan['scene'], 'alignment')
        x = h._npz(prep/'geo'/(key+'.npz'), geo[key], (*h.CAL, 'actions_m', 'depth_m'))
        verified_bank(uid, x['actions_m'][np.argsort(entry['order'])])
        _, _, time = _calibration(*(x[k] for k in h.CAL))
        primary = dict(mech=plan['base_law'], param=plan['arms_param'][row['arm']],
                       **{k: plan[k] for k in ('theta0', 'v0', 'p0')})
        models = []
        for r, cfg in enumerate((primary, plan['actor2_cfg'])):
            tri, radius, item = o.mesh(base, plan[f'actor{r+1}'])
            require(item == rec['models'][r] and (r == 0 or tri is not None), 'actor')
            models.append(None if tri is None else (tri, radius, *h.past(cfg, time-time[-1])))
        m = hist == i
        checks = dict(counts=s['counts'][j], hits=s['hits'][m], first=s['first'][m],
                      gap=raw['gap'][i, 1, act[m]])
        bound[m], exact[m] = scan(x, models, plan['actor2_cfg'],
                                  x['actions_m'][act[m]][:, [0, 2]], checks)
    require(np.array_equal(bound[..., 1]+o.TOL < .199, s['hits'] > 0), 'frame verification')
    require((exact <= bound[..., 1].min(1)+o.TOL).all(), 'projection bound')
    summary = {}
    for name, sel in [('missing', ~s['control']), ('control', s['control'])]:
        summary[name] = {k: report(bound[sel][:, t].min(1), exact[sel])
                         for k, t in dense.WINDOWS.items()}
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, bounds=bound, axis=exact, history=hist, action=act, control=s['control'])
    h.dump(out/'done.json', dict(source=J, binary=h.digest(binary), private=h.digest(out/'private.npz'),
                                 summary=h.dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
