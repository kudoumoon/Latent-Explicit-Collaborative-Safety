"""M52. Learn point contributions using group outcomes and known point labels.
OUT DATA BANK FIT SITE M46 OWNER MODEL SWAPS. Development only.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from . import group_edit as ge, group_model as gm
from .leverage import OWNER, check, digest, load, pinned, seal
from .signature_targets import save

gf = ge.gf
SEED = 6852
N = 256


def design(arm, mode, x):
    check(x.shape[1] == 27, 'point features')
    if mode == 'size':
        return x[:, :0]
    if mode == 'wrong':
        return np.c_[x[:, :8], x[:, 14:20]]
    keep = 8 if arm == 'geometry' or mode == 'plain' else 14
    return np.c_[x[:, :keep], x[:, 20:]] if mode == 'edge' else x[:, :keep]


def modes(arm):
    return ['size', 'group', 'joint', 'edge']+(['plain', 'wrong'] if arm == 'hy' else [])


def point_context(xyz, delta, edges):
    """Compute before any masking. Singleton has zero edges."""
    x = np.zeros((len(xyz), 7))
    if len(edges):
        i, j = edges.T
        change = delta[:, i]-delta[:, j]
        current = xyz[i]-xyz[j]
        stretch = np.linalg.norm(current+change, axis=-1)-np.linalg.norm(current, axis=-1)
        row = np.c_[np.linalg.norm(change, axis=-1).T, np.abs(stretch).T]
        for side in (i, j):
            np.add.at(x[:, 0], side, 1.)
            np.add.at(x[:, 1:], side, row)
        x[:, 1:] /= np.maximum(1., x[:, :1])
        x[:, 0] = x[:, 0] > 0
    return x


def point_targets(mask, lo, hi):
    return np.select([~mask, hi < -.001, lo > .001], [0, 1, 0], default=-1)


def group_indices(lengths):
    check(len(lengths) and np.all(lengths > 0), 'nonempty groups')
    return np.repeat(np.arange(len(lengths)), lengths), np.cumsum(lengths)-lengths


def objective(theta, x, group, start, y, weight, status, local):
    z = theta[0]+x @ theta[1:]
    maximum = np.maximum.reduceat(z, start)
    ex = np.exp(z-maximum[group])
    total = np.add.reduceat(ex, start)
    logit = maximum+np.log(total)
    value = weight @ np.logaddexp(0., logit*(1.-2*y))
    grad = ((expit(logit)-y)*weight/total)[group]*ex
    value += local @ np.logaddexp(0., z*(1.-2*status))
    grad += local*(expit(z)-status)
    return (value+.0005*(theta[1:] @ theta[1:]),
            np.r_[grad.sum(), x.T @ grad+.001*theta[1:]])


def learn(x, n, hist, target, status, joint):
    group, start = group_indices(n)
    check(np.isfinite(x).all() and len(x) == len(status) == len(group)
          and set(np.unique(target)) == {0, 1} and np.isin(status, [-1, 0, 1]).all(), 'batch')
    w = gm.mass(hist)
    local = np.zeros(len(x))
    if joint:
        count = np.add.reduceat((status >= 0).astype(int), start)
        ok = count > 0
        check(ok.any(), 'known point targets')
        scale = np.zeros(len(n))
        scale[ok] = gm.mass(hist[ok])/count[ok]
        local = scale[group]*(status >= 0)
        check(abs(local.sum()-1.) < 1.e-10 and (local[status < 0] == 0).all(), 'mass')
    keep = np.ptp(x, axis=0) > 0
    mu, std = x[:, keep].mean(0), x[:, keep].std(0)
    scaled = (x[:, keep]-mu)/std
    args = (scaled, group, start, target, w, status, local)
    res = minimize(objective, np.zeros(1+scaled.shape[1]), args=args, method='L-BFGS-B',
                   jac=True, options=dict(maxcor=32, maxiter=200, ftol=1.e-13, gtol=1.e-9))
    print('optimization', res.nit, res.nfev, res.fun, np.linalg.norm(res.jac), res.message, flush=True)
    check(res.success and np.isfinite(res.x).all() and np.linalg.norm(res.jac) < 1.e-5,
          'nonconvergence '+str(res.message))
    coef = np.zeros(x.shape[1])
    coef[keep] = res.x[1:]/std
    theta = np.r_[res.x[0]-mu @ coef[keep], coef]
    check(np.allclose(x @ coef+theta[0], scaled @ res.x[1:]+res.x[0], atol=1.e-9, rtol=1.e-9),
          'standardization')
    return theta, dict(it=int(res.nit), calls=int(res.nfev), value=float(res.fun), grad=float(np.linalg.norm(res.jac)),
                       points=len(group), groups=len(w), labels=int((local > 0).sum()))


def features(values, z, view, arm):
    table, sites, held = [z[arm+'_'+name] for name in ('groups', 'sites', 'held')]
    h, k, a, pick, n = table.T
    idx = values['index']
    rows = {(j, f): i for i, (j, f) in enumerate(idx)}
    owner = np.array([rows[j, f] for j, f in zip(h, k)])
    history = idx[:, 0]
    prior = values['source'].mean(1)
    motion = values[arm+'_offset']
    conc, look = values[arm+'_concentration'], values[arm+'_appearance']
    wrong = values['shifted_appearance']
    gap = gf.sc.sweep(view.point[history], view.plane[history], view.action[history], motion)
    support = (gap < -.001) & values['valid'][history, None]
    check(support.sum() == len(sites), 'point count')
    g, start = group_indices(n)
    i = owner[g]
    check(np.array_equal(held, values['fold'][h] == k) and support[i, a[g], sites].all(),
          'M50 alignment')
    x = np.c_[prior[i, sites], -gap[i, a[g], sites], np.linalg.norm(motion[i, :, sites].astype(float), axis=-1),
              conc[i, :, sites], look[i, :, sites].reshape(-1, 6), wrong[i, :, sites].reshape(-1, 6)]
    extra = []
    for j, (off, count) in enumerate(zip(start, n)):
        loc = sites[off:off+count]
        mask = np.zeros(1560, bool)
        mask[loc] = True
        xyz = view.point[h[j]]
        (nodes, edges), = list(gm.groups(mask, xyz))
        check(np.array_equal(loc, nodes), 'group adjacency')
        extra.append(point_context(xyz[loc], motion[owner[j]][:, loc].astype(float), edges))
    check(np.array_equal(np.maximum.reduceat(x[:, 0], start), z[arm+'_features'][:, 0]), 'prior')
    return np.c_[x, np.concatenate(extra)], table, sites, held


def collapse(table, sites, logits, maximum=False):
    h, _, a, _, n = table.T
    _, start = group_indices(n)
    group = np.maximum.reduceat(logits, start) if maximum else np.logaddexp.reduceat(logits, start)
    best = np.array([loc[np.argmax(logits[j:j+len(loc)])]
                     for j, loc in ((j, sites[j:j+t]) for j, t in zip(start, n))])
    peak, winner = gm.collapse(expit(group), h, a, 162)
    return peak, np.where(winner >= 0, best[winner], -1)


def train(z, arrays, arm, x, table, sites, held, loc):
    h, k, a, pick, n = table.T
    group, _ = group_indices(n)
    label = z[arm+'_labels']
    use = held[group]
    check(np.array_equal(held, label == -2) and np.all(h[~held] < 39), 'F3 only')
    status = np.full(len(sites), -2)
    tr = group[~use]
    mask, lo, hi = (loc[col] for col in ('masks_active', 'lower_m', 'upper_m'))
    pos = (h[tr], a[tr], sites[~use])
    status[~use] = point_targets(mask[h[tr], sites[~use]], lo[pos], hi[pos])
    reports = {}
    for mode in modes(arm):
        design_x = design(arm, mode, x)
        logits = np.full(use.sum(), np.nan)
        weights, record = [], []
        for f in range(4):
            ok = (k == f) & (label >= 0)
            sample = ok[group]
            test = k[group[use]] == f
            check((arrays['fold'][h[ok]] != f).all() and (status[sample] >= -1).all(), 'train rows')
            print('fit', arm, mode, f, flush=True)
            theta, spec = learn(design_x[sample], n[ok], h[ok], label[ok],
                                status[sample], mode not in ('size', 'group'))
            weights.append(theta)
            record.append(spec)
            logits[test] = design_x[use][test] @ theta[1:]+theta[0]
        check(np.isfinite(logits).all(), 'held logits')
        name = arm+'_'+mode
        arrays[name+'_theta'] = np.stack(weights)
        arrays[name+'_logit'] = logits
        reports[mode] = record
    arrays[arm+'_held_x'] = x[use]
    arrays[arm+'_held_table'] = table[held]
    arrays[arm+'_held_sites'] = sites[use]
    for mode in modes(arm)+['max']:
        name = arm+'_'+mode
        logits = arrays[arm+'_'+('joint' if mode == 'max' else mode)+'_logit']
        peak, point = collapse(table[held], sites[use], logits, mode == 'max')
        fixed = z['fixed']
        risk = fixed+(1.-fixed)*peak
        arrays[name+'_risk'], arrays[name+'_pick'] = risk, point
        arrays[name] = (risk >= .5) | z[arm+'_face']
        arrays[name+'_scope'] = ge.supplement(z[arm+'_native'], arrays[arm+'_post'], arrays[name])
    return reports

def local_order(score, label, hist, g, component):
    """A positive and a clear, active negative from the very same group."""
    records = []
    for j in np.unique(g[label == 0]):
        ix = np.flatnonzero(g == j)
        x, y = score[ix[label[ix] == 0]], score[ix[label[ix] == 1]]
        if not len(y):
            continue
        d = x[:, None]-y[None]
        records.append((hist[j], j, len(x), len(y), ((d > 0)+.5*(d == 0)).mean()))
    if not records:
        return dict(groups=0, histories=0, macro=None, values={}, comparisons=0)
    h, _, n, m, v = np.array(records).T
    per = {int(i): v[h == i].mean() for i in np.unique(h)}
    values = {str(c): float(np.mean([s for i,s in per.items() if component[i] == c]))
              for c in np.unique(component[list(per)])}
    return dict(groups=len(records), histories=len(per), macro=float(np.mean(list(values.values()))),
                values=values, comparisons=int(n @ m), rows=records)


def subgroup_indices(xyz, sites, keep):
    mask = np.zeros(1560, bool)
    mask[sites[keep]] = True
    return [np.searchsorted(sites, subset) for subset, _ in gm.groups(mask, xyz)]


def edit(score, subgroups):
    """Use frozen point logits on each surviving connected subset."""
    value = np.zeros(len(score))
    for ix in subgroups:
        value = np.maximum(value, expit(np.logaddexp.reduce(score[:, ix], axis=1)))
    return value


def evidence(z, arrays, view, loc, arm):
    table = arrays[arm+'_held_table']
    h, _, a, _, n = table.T
    g, start = group_indices(n)
    sites = arrays[arm+'_held_sites']
    ids = np.flatnonzero(h < 39)
    use = h[g] < 39
    idx = (h[g][use], a[g][use], sites[use])
    labels = gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])[idx]
    check(np.array_equal(use, np.arange(len(use)) < use.sum()), 'F3 order')
    component = loc['component']
    fields = arrays[arm+'_held_x'][use]
    scores = {m: arrays[arm+'_'+m+'_logit'][use] for m in modes(arm)}
    scores.update(prior=fields[:, 0], depth=fields[:, 1])
    order = {m: local_order(s, labels, h, g[use], component) for m, s in scores.items()}
    active = loc['code'] == 2
    vals = np.stack([scores[m] for m in modes(arm)])
    rng = np.random.default_rng(SEED)
    peaks = np.zeros((len(vals), 3, N+1, 39, 34))
    drift = 0.
    for j in ids:
        sl = slice(start[j], start[j]+n[j])
        selected = labels[sl] == 0
        perms = np.vstack((np.arange(n[j]), rng.permuted(np.tile(np.arange(n[j]), (N, 1)), axis=1)))
        all_scores = vals[:, sl][:, perms]
        p = expit(np.logaddexp.reduce(all_scores, axis=-1))
        drift = max(drift, float(np.max(np.abs(p-p[:, :1]))))
        target = peaks[:, :, :, h[j], a[j]]
        target[:, 0] = np.maximum(target[:, 0], p)
        for i, keep in enumerate((selected, ~selected), 1):
            subgroups = subgroup_indices(view.point[h[j]], sites[sl], keep)
            for t, row in enumerate(all_scores):
                changed = edit(row, subgroups)
                check((changed <= p[t]+1.e-12).all(), 'withdrawal monotonicity')
                target[t, i] = np.maximum(target[t, i], changed)
    fixed = z['fixed'][:39]
    face = z[arm+'_face'][:39]
    risk = fixed+(1.-fixed)*peaks
    alarm = (risk >= .5) | face
    check(drift < 1.e-12 and (alarm[:, 0] == alarm[:, 0, :1]).all(), 'permutation identity')
    detail = {}
    for t, mode in enumerate(modes(arm)):
        name = arm+'_'+mode
        check(np.array_equal(alarm[t, 0, 0], arrays[name][:39]) and
              np.max(np.abs(risk[t, 0, 0]-arrays[name+'_risk'][:39])) < 1.e-12, 'native replay')
        passed = alarm[t, 0] & alarm[t, 1] & ~alarm[t, 2]
        counts = (passed & active).sum((1, 2))
        detail[mode] = dict(active=int((active & alarm[t, 0, 0]).sum()),
                            double=int(counts[0]), perm_mean=float(counts[1:].mean()),
                            perm_range=[int(counts[1:].min()), int(counts[1:].max())],
                            examples={str(a): dict(risk=risk[t, :, 0, 10, a].tolist(),
                                      perm_both=int(passed[1:, 10, a].sum()),
                                      perm_mean=risk[t, :, 1:, 10, a].mean(1).tolist())
                                      for a in (0, 22)})
        arrays[name+'_edits'] = risk[t, :, 0]
        arrays[name+'_double_counts'] = counts
    return dict(order=order, edits=detail, labels=np.bincount(labels, minlength=4).tolist(),
                drift=drift)


def main(out, data, bank, fit, site, review, owner, model, swaps):
    torch.set_num_threads(3)
    ids, public = gf.sc.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    view = gf.sc.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    fits, audit = {}, {}
    with (load(out, bank, gf.BANK) as bk, load(out, fit, ge.FIT) as z, load(out, review, ge.PIN) as r,
          np.load(site/'sites.npz') as loc):
        values = {k: bk[k] for k in bk.files}
        arrays = {key: z[key] for key in ('ids', 'fold', 'valid', 'action')}
        check(np.array_equal(ids, arrays['ids']) and np.array_equal(arrays['fold'][:39], loc['fold'])
              and np.array_equal(arrays['ids'], r['ids']) and np.array_equal(view.action, arrays['action']),
              'version alignment')
        for arm in gf.ARMS:
            arrays[arm+'_post'] = r[arm+'_mirror_post']
            check(np.array_equal(r[arm+'_mirror_pre'], z[arm+'_native']), 'baseline')
            fields = features(values, z, view, arm)
            fits[arm] = train(z, arrays, arm, *fields, loc)
            print('trained', arm, flush=True)
        files = {'predictions.npz': save(out, 'predictions.npz', **arrays)}
        for arm in gf.ARMS:
            audit[arm] = evidence(z, arrays, view, loc, arm)
            print('edited', arm, flush=True)
    with load(out, owner, OWNER) as o, load(out, model, ge.base.MODEL) as m, load(out, swaps, gf.sc.SWAPS) as sw:
        selected = {key: arrays[key] for key in ('ids', 'action')}
        names = []
        for arm in gf.ARMS:
            selected[arm+'_post'] = arrays[arm+'_post']
            for mode in modes(arm)+['max']:
                name = arm+'_'+mode
                names.append(name)
                for key in [name, name+'_scope']:
                    selected[key] = arrays[key]
        panels = ge.decisions(selected, o, m, sw)
        arrays.update(selected)
        arrays['y'] = arrays['danger']
    with np.load(site/'sites.npz') as loc:
        location = ge.base.locations(arrays, loc, names)
    files['cases.npz'] = save(out, 'cases.npz', **arrays)
    # Convert NumPy integers in the per-group audit to portable scalars.
    audit = json.loads(json.dumps(audit, default=lambda x: x.item(), allow_nan=False))
    seal(out, files=files, script=digest(Path(__file__)), bank=gf.BANK, fit=ge.FIT, review=ge.PIN,
         site=gf.sc.al.c.SITE, owner=OWNER, swaps=gf.sc.SWAPS, model=ge.base.MODEL,
         seed=SEED, repeats=N, maxcor=32, fits=fits, panels=panels, audit=audit, locations=location,
         scope='Offline development. Edit order native/only certified/drop certified. '
               'Labels certified, clear active, uncertain, background. Local order rows '
               'history, group index, certified count, clear count, probability. '
               'Panels compare to M46 within arm as M51. No real-world intervention.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
