"""M54: conditional same-site movement ranking. OUT DATA BANK FIT SITE M52 OWNER MODEL SWAPS."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from . import cross_support as cs
from .leverage import OWNER, check, digest, load, pinned, seal
from .signature_targets import save

ps = cs.ps
ge, gf = ps.ge, ps.gf
MODES = ('base', 'rank', 'motion', 'motion_rank', 'depth_look', 'relation', 'relation_rank',
         'plain', 'wrong')
PAIR = ('rank', 'motion_rank', 'depth_look', 'relation_rank', 'plain', 'wrong')


def uniform(offset, lag):
    check(lag in (6, 12), 'velocity anchor')
    scale = np.array([24., 12., 6.])/lag
    return offset[:, [2 if lag == 6 else 1]].astype(float)*scale[None, :, None, None]


def design(x, delta, mode):
    check(mode in MODES and delta.shape == (len(x), 3) and x.shape[1] >= 20, 'design')
    if mode == 'plain':
        return np.c_[x[:, :8], delta]
    if mode in ('rank', 'base'):
        return x[:, :14]
    if mode in ('motion', 'motion_rank'):
        return np.c_[x[:, :14], delta]
    visual = x[:, 14:20] if mode == 'wrong' else x[:, 8:14]
    effect = x[:, 1:2] if mode == 'depth_look' else delta
    terms = (visual[:, :, None]*effect[:, None, :]).reshape(len(x), -1)
    if mode == 'depth_look':
        return np.c_[x[:, :14], terms]
    return np.c_[x[:, :8], visual, delta, terms]


def pairs(h, a, sites, labels):
    """Call for one split only. Group-known filtering is for training only."""
    ids = h*1560+sites
    check(len(np.unique(ids*34+a)) == len(ids), 'duplicate candidate at site')
    bucket = {}
    for i in np.flatnonzero(labels < 2):
        bucket.setdefault(ids[i], [[], []])[labels[i]].append(i)
    rows = [(i, j) for left, right in bucket.values() for i in left for j in right]
    check(len(rows) > 0, 'no contrast')
    i, j = np.array(rows).T
    check((a[i] != a[j]).all() and (labels[i] == 0).all() and (labels[j] == 1).all(),
          'active positives vs active negatives')
    points, ix, count = np.unique(ids[i], return_inverse=True, return_counts=True)
    w = ps.gm.mass(points//1560)[ix]/count[ix]
    check(abs(w.sum()-1.) < 1.e-10, 'comparison weights')
    return i, j, w


def cost(theta, absolute, difference, weight):
    loss, grad = ps.objective(theta, *absolute)
    if len(weight):
        logits = difference @ theta[1:]
        loss += weight @ np.logaddexp(0., -logits)
        grad[1:] -= difference.T @ (weight*expit(-logits))
    return loss, grad


def fit(x, n, h, target, labels, ix, ranked):
    group, start = ps.group_indices(n)
    known = labels != 2
    status = np.select([~known, labels == 0], [-1, 1], default=0)
    count = np.add.reduceat(known.astype(int), start)
    check(np.isin(labels, [0, 1, 2, 3]).all() and (count > 0).any(), 'known groups')
    weight = ps.gm.mass(h)
    scale = np.zeros(len(n))
    ok = count > 0
    scale[ok] = ps.gm.mass(h[ok])/count[ok]
    local = scale[group]*known
    keep = np.ptp(x, axis=0) > 0
    mu, std = x[:, keep].mean(0), x[:, keep].std(0)
    norm = (x[:, keep]-mu)/std
    i, j, w = ix
    difference = norm[i]-norm[j]
    res = minimize(cost, np.zeros(1+norm.shape[1]),
                   args=((norm, group, start, target, weight, status, local),
                         difference, w if ranked else []),
                   method='L-BFGS-B', jac=True,
                   options=dict(maxcor=32, maxiter=200, ftol=1.e-13, gtol=1.e-9))
    grad = float(np.linalg.norm(res.jac))
    print('fit', res.nit, res.fun, grad, res.message, flush=True)
    check(res.success and np.isfinite(res.x).all() and grad < 1.e-5, 'fit failed')
    coef = np.zeros(x.shape[1])
    coef[keep] = res.x[1:]/std
    theta = np.r_[res.x[0]-mu @ coef[keep], coef]
    check(np.allclose(x @ theta[1:]+theta[0], norm @ res.x[1:]+res.x[0],
                      atol=1.e-9, rtol=1.e-9), 'transform')
    return theta, dict(it=int(res.nit), grad=grad, loss=float(res.fun), pairs=len(w),
                       n=len(group), histories=np.unique(h).tolist())


def shifted(x, h, sites):
    y = x.copy()
    for b in np.unique(h):
        ids = np.flatnonzero(h == b)
        _, first, ix = np.unique(sites[ids], return_index=True, return_inverse=True)
        check(np.array_equal(x[ids, 8:14], x[ids[first[ix]], 8:14]), 'shared visual')
        y[ids, 8:14] = x[ids[np.roll(first, 1)[ix]], 8:14]
    return y


def condition(values, z, view):
    x, table, sites, held = ps.features(values, z, view, 'hy')
    h, k, a, _, n = table.T
    group, _ = ps.group_indices(n)
    idx = values['index']
    lookup = {tuple(row): i for i, row in enumerate(idx)}
    slots = np.array([lookup[key] for key in zip(h, k)])[group]
    # Only sweep the preselected point/action pairs. No support reselection.
    now = h[group]
    xyz = view.point[now, sites, None, :]
    plane = view.plane[now]
    action = view.action[now, a[group], None, :]
    off = values['hy_offset'][slots, :, sites, :][:, :, None, :]
    depths = []
    for hypothesis in (off, np.zeros_like(off), uniform(off, 6), uniform(off, 12)):
        parts = []
        for start in range(0, len(sites), 4096):
            sl = slice(start, start+4096)
            inputs = [torch.as_tensor(q[sl], dtype=torch.float64)
                      for q in (xyz, hypothesis, plane, action)]
            parts.append(-gf.sc.al.mm.clearance(*inputs).numpy()[:, 0, 0])
        depths.append(np.concatenate(parts))
    check(np.isfinite(depths).all() and np.max(np.abs(depths[0]-x[:, 1])) < 1.e-8,
          'paired sweep check')
    return x, table, sites, held, np.column_stack(depths[1:])-x[:, 1:2]

def training(z, old, data, labels, out):
    x, table, sites, held, delta = data
    h, k, a, _, n = table.T
    group, _ = ps.group_indices(n)
    test = held[group]
    target = z['hy_labels']
    check(np.array_equal(held, target == -2) and np.array_equal(table[held], old['hy_held_table'])
          and np.array_equal(x[test], old['hy_held_x']) and np.array_equal(sites[test], old['hy_held_sites']),
          'M52 support identity')
    out.update(table=table[held], sites=sites[test], depth=x[test, 1], delta=delta[test])
    results = {}
    for mode in MODES:
        raw = design(x, delta, mode)
        params, report = [], []
        for f in range(4):
            groups = (k == f) & (target >= 0)
            sel = groups[group]
            owner = group[sel]
            hist = h[owner]
            check((hist < 39).all() and (out['fold'][hist] != f).all(), 'train history')
            status = labels[hist, a[owner], sites[sel]]
            ix = pairs(hist, a[owner], sites[sel], status)
            print(mode, f, flush=True)
            theta, meta = fit(raw[sel], n[groups], h[groups], target[groups], status, ix, mode in PAIR)
            params.append(theta)
            report.append(meta)
        params = np.stack(params)
        out[mode+'_theta'] = params
        results[mode] = report
        row = k[group[test]]
        check(np.array_equal(row, out['fold'][h[group[test]]]), 'held fold')
        for key in ([mode, 'rotate'] if mode == 'relation_rank' else [mode]):
            pred = raw[test] if key != 'rotate' else design(
                shifted(x[test], h[group[test]], sites[test]), delta[test], mode)
            point = np.empty(len(pred))
            for f in range(4):
                point[row == f] = pred[row == f] @ params[f, 1:]+params[f, 0]
            check(np.isfinite(point).all(), 'logits')
            prefix = 'hy_'+key
            out[prefix+'_logit'] = point
            peak, pick = ps.collapse(table[held], sites[test], point)
            risk = z['fixed']+(1-z['fixed'])*peak
            out[prefix+'_risk'], out[prefix+'_pick'] = risk, pick
            out[prefix] = (risk >= .5) | z['hy_face']
            out[prefix+'_scope'] = ge.supplement(z['hy_native'], out['hy_post'], out[prefix])
    check(np.array_equal(out['hy_base'], old['hy_joint']) and
          np.array_equal(out['hy_base_pick'], old['hy_joint_pick']) and
          np.max(np.abs(out['hy_base_logit']-old['hy_joint_logit'])) < 1.e-6, 'base reconstruction')
    return results


def performance(arr, truth, component):
    h, _, a, _, n = arr['table'].T
    g, _ = ps.group_indices(n)
    keep = h[g] < 39
    hist, act, site = h[g[keep]], a[g[keep]], arr['sites'][keep]
    y = truth[hist, act, site]
    i, j, _ = pairs(hist, act, site, y)
    weight_key = hist[i]*1560+site[i]
    keys, ix, count = np.unique(weight_key, return_inverse=True, return_counts=True)
    check(len(i) == 809 and len(keys) == 257, 'M53 evaluation')
    arr['pair_index'] = np.column_stack((hist[i], site[i], act[i], act[j]))
    depth = arr['depth'][keep]
    scores = dict(depth=depth)
    for k, name in enumerate(['static', 'recent6', 'recent12']):
        scores[name] = depth+arr['delta'][keep, k]
    for mode in MODES+('rotate',):
        scores[mode] = arr['hy_'+mode+'_logit'][keep]
    ref = cs.wins(depth[i]-depth[j])
    results = {}
    for key, score in scores.items():
        win = cs.wins(score[i]-score[j])
        arr[key+'_win'] = win
        values = np.bincount(ix, weights=win)/count
        histories, per = cs.mean_rows(keys//1560, component, values)
        check(histories == 15 and len(per) == 10, 'component identity')
        gains = {}
        for c in per:
            where = component[hist[i]] == c
            gains[c] = [int((where & mask).sum()) for mask in (
                (win == 1) & (ref == 0), (win == 0) & (ref == 1), win == .5,
                win > ref, win < ref, where)]
        part = ps.local_order(score, y, h, g[keep], component)
        results[key] = dict(macro=float(np.mean(list(per.values()))), component=per, changes=gains,
                            local=part['macro'], ties=int((win == .5).sum()))
    return results


def main(out, data, bank, fit_dir, site, pointset, owner, model, swaps):
    torch.set_num_threads(3)
    ids, public = gf.sc.al.c.ir.public_inputs(data)
    obs = {k: v[ids] for k, v in public.items()}
    view = gf.sc.al.c.ray.estimate(dict(obs, valid=obs['z'] > 0))
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    with (load(out, bank, gf.BANK) as bk, load(out, fit_dir, ge.FIT) as z,
          load(out, pointset, cs.PIN) as old, np.load(site/'sites.npz') as loc):
        arr = {k: z[k] for k in ('ids', 'valid', 'fold', 'action')}
        check(all(np.array_equal(old[k], v) for k, v in arr.items())
              and np.array_equal(ids, z['ids']) and np.array_equal(ids, bk['ids'])
              and np.array_equal(view.action, arr['action'])
              and np.array_equal(loc['fold'], arr['fold'][:39]), 'alignment')
        for arm in gf.ARMS:
            arr[arm+'_post'] = old[arm+'_post']
        fields = condition({k: bk[k] for k in bk.files}, z, view)
        truth = gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
        fits = training(z, old, fields, truth, arr)
        files = {'predictions.npz': save(out, 'predictions.npz', **arr)}
        measures = performance(arr, truth, loc['component'])
    with load(out, owner, OWNER) as o, load(out, model, ge.base.MODEL) as m, load(out, swaps, gf.sc.SWAPS) as sw:
        names = ['hy_'+k for k in MODES+('rotate',)]
        selected = {k: arr[k] for k in ['ids', 'action']+[a+'_post' for a in gf.ARMS]+
                    names+[key+'_scope' for key in names]}
        panels = ge.decisions(selected, o, m, sw)
        arr.update(selected)
        arr['y'] = arr['danger']
    with np.load(site/'sites.npz') as loc:
        locations = ge.base.locations(arr, loc, names)
    files['cases.npz'] = save(out, 'cases.npz', **arr)
    seal(out, files=files, script=digest(Path(__file__)), bank=gf.BANK, fit=ge.FIT, pointset=cs.PIN,
         owner=OWNER, model=ge.base.MODEL, swaps=gf.sc.SWAPS, site=gf.sc.al.c.SITE,
         fits=fits, measures=measures, panels=panels, locations=locations,
         scope='Offline development, shared HY support. Changes by component relative to depth '
               'wrong-to-right, right-to-wrong, ties, improved, harmed, total. '
               'M46 alarm reference. No physical recertification.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
