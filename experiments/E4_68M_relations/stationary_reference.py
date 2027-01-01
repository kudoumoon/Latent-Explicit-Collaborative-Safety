"""M55. Reference trajectory and two-axis conditional supervision.
OUT DATA BANK FIT SITE M52 M54 OWNER MODEL SWAPS. Development only.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import conditional_motion as cm
from .leverage import OWNER, check, digest, load, pinned, seal
from .signature_targets import save

ps, ge, gf = cm.ps, cm.ge, cm.gf
MODES = ('anchor', 'unanchored', 'action', 'space', 'absolute', 'plain', 'adaptive', 'wrong')
PIN = '7c2ff8d132bff00094c04f00c26cc990802e32bf802ab1736b1827983f3aba3d'


def baseline(depth, zero):
    return zero[:, 1]+(depth[:, 3]-zero[:, 3])


def reference(values, view, fields):
    x, table, sites, held, delta = fields
    h, k, _, _, n = table.T
    g, _ = ps.group_indices(n)
    lookup = {tuple(row): i for i, row in enumerate(values['index'])}
    slots = np.array([lookup[key] for key in zip(h, k)])[g]
    # One no-motion reference per site across all 34 actions of the same history.
    keys, first, ix = np.unique(slots*1560+sites, return_index=True, return_inverse=True)
    b = h[g[first]]
    loc = sites[first]
    xyz, plane = view.point[b, loc, None, :], view.plane[b]
    off = values['hy_offset'][slots[first], :, loc, :][:, :, None, :]
    action = np.zeros((len(keys), 1, 3))
    out = []
    for move in (off, np.zeros_like(off), cm.uniform(off, 6), cm.uniform(off, 12)):
        parts = []
        for start in range(0, len(b), 4096):
            sl = slice(start, start+4096)
            inputs = [torch.as_tensor(q[sl], dtype=torch.float64) for q in (xyz, move, plane, action)]
            parts.append(-gf.sc.al.mm.clearance(*inputs).numpy()[:, 0, 0])
        out.append(np.concatenate(parts))
    zero = np.column_stack(out)[ix]
    depth = np.c_[x[:, 1], x[:, 1:2]+delta]
    check(np.isfinite(zero).all() and (depth[:, 1]+1.e-8 >= zero[:, 1]).all(),
          'static sweep must include initial state')
    return depth, zero


def design(x, d, z, mode):
    check(mode in MODES and d.shape == z.shape == (len(x), 4), 'reference design')
    app = x[:, 14:20] if mode == 'wrong' else x[:, 8:14]
    base = np.c_[x[:, :1], x[:, 2:8]]
    if mode != 'plain':
        base = np.c_[base, app]
    if mode == 'unanchored':
        return np.c_[base, d]
    if mode in ('adaptive', 'wrong'):
        base = np.c_[base, app.mean(1, keepdims=True)*(d-z)]
    return np.c_[base, d, z]


def score(x, theta, expanded):
    value = x @ theta[1:]+theta[0]
    if not expanded:
        return value
    v = theta[-8:-4]
    w = theta[-4:]+v
    z = x[:, -4:]
    reconstructed = (x[:, :-8] @ theta[1:-8]+theta[0]+z @ w+(x[:, -8:-4]-z) @ v)
    check(np.max(np.abs(reconstructed-value)) < 1.e-9, 'same physical field')
    return value


def space_pairs(h, group, label):
    pos, neg, groups = [], [], []
    for k in np.unique(group[label == 0]):
        good = np.flatnonzero((group == k) & (label == 0))
        other = np.flatnonzero((group == k) & (label == 1))
        if not len(other):
            continue
        pos.extend(np.repeat(good, len(other)))
        neg.extend(np.tile(other, len(good)))
        groups.append(k)
    check(len(groups) > 0, 'no spatial comparisons')
    i, j = np.array(pos), np.array(neg)
    ids, ix, count = np.unique(group[i], return_inverse=True, return_counts=True)
    weights = ps.gm.mass(h[ids])[ix]/count[ix]
    check(np.array_equal(group[i], group[j]) and abs(weights.sum()-1.) < 1.e-10, 'spatial weights')
    return i, j, weights


def losses(a, s, mode):
    if mode in ('action', 'absolute'):
        return a
    if mode == 'space':
        return s
    return tuple(np.concatenate([u, v]) for u, v in zip(a, s))


def learn(z, fields, d, zero, truth, arr):
    x, table, sites, held, _ = fields
    h, k, a, _, n = table.T
    g, _ = ps.group_indices(n)
    use = held[g]
    label = z['hy_labels']
    arr.update(table=table[held], sites=sites[use], depths=d[use], zero=zero[use])
    specs = {}
    for mode in MODES:
        features = design(x, d, zero, mode)
        params, spec = [], []
        for fold in range(4):
            rows = (k == fold) & (label >= 0)
            pick = rows[g]
            owner = g[pick]
            hist = h[owner]
            check((hist < 39).all() and (arr['fold'][hist] != fold).all(), 'no test rows')
            status = truth[hist, a[owner], sites[pick]]
            ac = cm.pairs(hist, a[owner], sites[pick], status)
            sp = space_pairs(h, owner, status)
            ix = losses(ac, sp, mode)
            print(mode, fold, flush=True)
            theta, meta = cm.fit(features[pick], n[rows], h[rows], label[rows], status,
                                 ix, mode != 'absolute')
            params.append(theta)
            spec.append(dict(meta, action_count=len(ac[0]), spatial_count=len(sp[0]),
                             action_hist=np.unique(hist[ac[0]]).tolist(),
                             spatial_hist=np.unique(hist[sp[0]]).tolist()))
        specs[mode] = spec
        arr[mode+'_theta'] = np.stack(params)
        values = np.full(use.sum(), np.nan)
        for fold in range(4):
            test = k[g[use]] == fold
            values[test] = score(features[use][test], params[fold], mode != 'unanchored')
        check(np.isfinite(values).all(), 'predictions')
        key = 'hy_'+mode
        peak, pick = ps.collapse(table[held], sites[use], values)
        risk = z['fixed']+(1-z['fixed'])*peak
        arr[key+'_logit'], arr[key+'_pick'], arr[key+'_risk'] = values, pick, risk
        arr[key] = (risk >= .5) | z['hy_face']
        arr[key+'_scope'] = ge.supplement(z['hy_native'], arr['hy_post'], arr[key])
    return specs

def axis_metrics(scores, i, j, key, group_h, component, ref):
    result = {}
    groups, ix, count = np.unique(key, return_inverse=True, return_counts=True)
    ref_win = cm.cs.wins(scores[ref][i]-scores[ref][j])
    for method, x in scores.items():
        y = cm.cs.wins(x[i]-x[j])
        vals = np.bincount(ix, weights=y)/count
        nh, by = cm.cs.mean_rows(group_h[groups], component, vals)
        result[method] = dict(macro=float(np.mean(list(by.values()))), component=by,
                              better=int((y > ref_win).sum()), worse=int((y < ref_win).sum()),
                              ties=int((y == .5).sum()))
        if method == 'fixed' and ref == 'recent12':
            check(np.array_equal(y, ref_win), 'fixed control identity')
    return dict(rows=len(i), groups=len(groups), histories=nh, reference=ref, scores=result)


def measure(arr, old, truth, comp):
    h, _, a, _, n = arr['table'].T
    group, _ = ps.group_indices(n)
    keep = h[group] < 39
    owner = group[keep]
    h0, a0, sites = h[owner], a[owner], arr['sites'][keep]
    y = truth[h0, a0, sites]
    scores = {k: arr['hy_'+k+'_logit'][keep] for k in MODES}
    for key in ('base', 'motion_rank', 'relation_rank'):
        scores[key] = old['hy_'+key+'_logit'][keep]
    d = arr['depths'][keep]
    for k, name in enumerate(['depth', 'static', 'recent6', 'recent12']):
        scores[name] = d[:, k]
    scores['fixed'] = baseline(d, arr['zero'][keep])
    i, j, _ = cm.pairs(h0, a0, sites, y)
    check(np.array_equal(old['pair_index'], np.column_stack((h0[i], sites[i], a0[i], a0[j]))),
          'paired roster')
    ac = axis_metrics(scores, i, j, h0[i]*1560+sites[i], np.arange(39*1560)//1560, comp, 'recent12')
    i, j, _ = space_pairs(h, owner, y)
    sp = axis_metrics(scores, i, j, owner[i], h, comp, 'static')
    check((ac['rows'], ac['groups'], sp['rows'], sp['groups']) == (809, 257, 17744, 38),
          'evaluation rows')
    return dict(action=ac, spatial=sp)


def main(out, data, bank, fit_dir, site, pointset, conditional, owner, model, swaps):
    torch.set_num_threads(3)
    ids, public = gf.sc.al.c.ir.public_inputs(data)
    obs = {k: v[ids] for k, v in public.items()}
    view = gf.sc.al.c.ray.estimate(dict(obs, valid=obs['z'] > 0))
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    with (load(out, bank, gf.BANK) as bk, load(out, fit_dir, ge.FIT) as z,
          load(out, pointset, cm.cs.PIN) as base, load(out, conditional, PIN) as old,
          np.load(site/'sites.npz') as loc):
        arr = {k: z[k] for k in ('ids', 'valid', 'fold', 'action')}
        check(all(np.array_equal(old[k], v) for k, v in arr.items())
              and np.array_equal(ids, z['ids']) and np.array_equal(ids, bk['ids'])
              and np.array_equal(view.action, arr['action'])
              and np.array_equal(loc['fold'], arr['fold'][:39]), 'alignment')
        for arm in gf.ARMS:
            arr[arm+'_post'] = old[arm+'_post']
        values = {k: bk[k] for k in bk.files}
        fields = cm.condition(values, z, view)
        d, zero = reference(values, view, fields)
        x, table, sites, held, _ = fields
        group, _ = ps.group_indices(table[:, 4])
        check(np.array_equal(table[held], old['table']) and np.array_equal(sites[held[group]], old['sites'])
              and np.array_equal(x[held[group]], base['hy_held_x']), 'M54 support')
        truth = gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
        fits = learn(z, fields, d, zero, truth, arr)
        files = {'predictions.npz': save(out, 'predictions.npz', **arr)}
        measures = measure(arr, old, truth, loc['component'])
    with load(out, owner, OWNER) as o, load(out, model, ge.base.MODEL) as m, load(out, swaps, gf.sc.SWAPS) as sw:
        names = ['hy_'+k for k in MODES]
        selected = {k: arr[k] for k in ['ids', 'action']+[a+'_post' for a in gf.ARMS]+
                    names+[key+'_scope' for key in names]}
        panels = ge.decisions(selected, o, m, sw)
        arr.update(selected)
        arr['y'] = arr['danger']
    with np.load(site/'sites.npz') as loc:
        locations = ge.base.locations(arr, loc, names)
    files['cases.npz'] = save(out, 'cases.npz', **arr)
    seal(out, files=files, script=digest(Path(__file__)), bank=gf.BANK, fit=ge.FIT,
         pointset=cm.cs.PIN, conditional=PIN, owner=OWNER, model=ge.base.MODEL,
         swaps=gf.sc.SWAPS, site=gf.sc.al.c.SITE, fits=fits, measures=measures,
         panels=panels, locations=locations, scope='M55 development only. No new observations.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
