"""M67. Teach route weights with same-point physical outcomes, F3 only."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from . import event_relink as er
from .leverage import check, digest, load, seal, pinned, OWNER
from .signature_targets import save

eh, ig, hc = er.eh, er.ig, er.hc
M66 = 'b1afac1a38c097ca41216d059f53c69c56a625bc862be608ad6dc9b67f89f7f9'
ARMS = ('none', 'teach', 'actions', 'sites', 'motion', 'geometry', 'shared', 'global_mean', 'shift')
EDITS = ('flat', 'roll', 'old_pi', 'new_pi')


def shuffle(labels, name, fold):
    """Permute known entries within each history, fixing site or action."""
    check(name in ('actions', 'sites'), 'shuffle axis')
    axis = 2 if name == 'actions' else 1
    rng = np.random.default_rng(6701+(axis == 1)+10*fold)
    target = labels.copy()
    rows = target.swapaxes(axis, 2)
    eligible = ((rows == 0).any(-1) & (rows == 1).any(-1))
    for i, j in zip(*np.where(eligible)):
        known = rows[i, j] < 2
        rows[i, j, known] = rng.permutation(rows[i, j, known])
    changes = np.sum(target != labels, axis=(1, 2))
    check(np.array_equal(target[labels >= 2], labels[labels >= 2]) and
          np.array_equal((target == 0).sum(axis), (labels == 0).sum(axis)) and
          changes.sum() > 0, 'shuffle support')
    return target, np.column_stack([eligible.sum(1), changes]).tolist()


def conditional(w, prior):
    check(np.all(prior > 0.), 'unidentifiable conditional support')
    q = w/prior[..., None, None]
    check(np.isfinite(q).all() and (q >= 0.).all() and (q <= 1.+1.e-12).all(), 'conditional')
    return q


def targets(x, w, prior, labels, valid, mode):
    i, j = np.where((labels < 2).any(-1))
    check(valid[i, j].all(), 'no observed source')
    y = labels[i, j]
    pos, neg = y == 0, y == 1
    check(pos.any() and neg.any(), 'label coverage')
    weight = .5*pos/pos.sum()+.5*neg/neg.sum()
    fx = x[i, j, :1] if mode == 'shared' else x[i, j]
    return fx, conditional(w[i, j], prior[i, j]), weight, pos


def objective(v, x, w, y, mode, aux):
    loss, grad = er.smooth(v, x, w, y, mode)
    if aux is None:
        return loss, grad
    a, q, weight, label = aux
    start = 5+x.shape[-1]
    ln = a@v[start:].reshape(-1, 3)
    pi = softmax(np.column_stack([ln, np.zeros(len(a))]), axis=-1)
    residual = np.einsum('il,ila->ia', pi, q)-label
    dpi = np.einsum('ia,ila->il', 2.*weight*residual, q)
    g = pi*(dpi-(pi*dpi).sum(-1, keepdims=True))
    grad[start:] += (a.T@g[:, :3]).ravel()
    return loss+(weight*residual**2).sum(), grad


def fit(x, w, y, mode, aux):
    n = x.shape[-1]
    extra = 3 if mode == 'shared' else 3*n
    rate = y.mean()
    init = np.r_[np.log(rate/(1.-rate)), np.full(4, np.log(np.expm1(1.))), np.zeros(n+extra)]
    opt = minimize(objective, init, args=(x, w, y, mode, aux), jac=True, method='L-BFGS-B',
                   bounds=[(None, None)]+[(-30., 30.)]*4+[(None, None)]*(n+extra),
                   options=dict(maxiter=600, maxcor=40, gtol=1.e-8, ftol=1.e-13))
    projected = opt.x-opt.jac
    projected[1:5] = np.clip(projected[1:5], -30., 30.)
    err = float(abs(opt.x-projected).max())
    check(opt.success and err < 1.e-5, str((opt.message, opt.nit, err)))
    base = er.smooth(opt.x, x, w, y, mode)[0]
    return er.physical_params(opt.x, mode), [int(opt.nit), err, float(base), float(opt.fun-base)]


def train(raw, support, prior, index, o, truth, z):
    y, folds, groups = z['active_block'], z['fold'], z['family']
    history, permutations = {k: [] for k in ARMS}, {}
    for f in range(4):
        te, tr = folds == f, folds != f
        check(not np.intersect1d(groups[tr], groups[te]).size, 'asset')
        take = eh.selection(index, np.arange(len(y)), o['fold'], f, True)
        check(np.array_equal(take[te], z['bank_row'][te]) and (index[take, 1] == f).all(), 'bank')
        labels = truth[tr].transpose(0, 2, 1)
        permutations[f] = dict(rows=np.flatnonzero(tr).tolist())
        for arm in ('hy', 'geometry'):
            tw, ew = support[arm][take[tr]], support[arm][take[te]]
            for name in ARMS:
                if (name == 'geometry') != (arm == 'geometry'):
                    continue
                field = name if name in raw else 'full'
                mode = 'shared' if name == 'shared' else 'local'
                mean, scale = eh.standardize(raw[field][take[tr]], z['valid'][tr])
                x = np.tanh((raw[field][take]-mean)*scale)
                x = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
                t = labels
                if name in ('actions', 'sites'):
                    t, permutations[f][name] = shuffle(t, name, f)
                aux = None if name == 'none' else targets(
                    x[tr], tw, prior[take[tr]], t, z['valid'][tr], mode)
                theta, diag = fit(x[tr], tw, y[tr], mode, aux)
                history[name].append(diag)
                z[f'{name}_theta_{f}'] = theta
                z[f'{name}_norm_{f}'] = np.r_[mean, scale]
                s, c, _, pi = er.model(theta, x[te], ew, mode)
                for suffix, value in [('', s), ('_gate', c*z['valid'][te]), ('_pi', pi)]:
                    z.setdefault(name+suffix, np.full((len(y), *value.shape[1:]), np.nan))[te] = value
                print(f, name, diag, flush=True)
            del tw, ew
    check(all(np.isfinite(v).all() for v in z.values()), 'incomplete')
    return history, permutations


def edit(pi, valid, method):
    result = pi.copy()
    for i, v in enumerate(valid):
        if method == 'flat':
            result[i, v] = pi[i, v].mean(0)
        elif method == 'roll':
            result[i, v] = np.roll(pi[i, v], v.sum()//2, axis=0)
        else:
            raise ValueError(method)
    return result


def evaluate(z, support, prior, truth, o, table, margin):
    ix = table[:, 0] < 39
    h, f, p = table[ix].T
    use = np.flatnonzero(ix)[truth[h, 0, p] < 3]
    h, f, p = table[use].T
    known = truth[h, :, p]
    m = margin[use]
    check(len(h) == len(set(zip(h, p))) == 4065 and (known < 2).sum() == 137839 and
          np.array_equal(f, z['fold'][h]) and (known == 0).sum() == 4702, 'point labels')
    i, a, b, kind, _, _ = ig.ev.mg.contrasts(known, m)
    mixed = kind == 3
    check(len(i) == 137628 and mixed.sum() == 2236, 'pair coverage')
    z['mixed'] = np.column_stack([r[mixed] for r in (h[i], p[i], a, b)])
    raw = m[i, 0, a]-m[i, 0, b]
    report, cases = {}, {}
    for name in (*ARMS, *EDITS):
        parent = 'none' if name == 'new_pi' else 'teach' if name in EDITS else name
        pi = z[parent+'_pi']
        if name in ('roll', 'flat'):
            pi = edit(pi, z['valid'], name)
        if name in ('old_pi', 'new_pi'):
            pi = z['none_pi' if name == 'old_pi' else 'teach_pi']
        w = support['geometry' if name == 'geometry' else 'hy']
        q = conditional(w[z['bank_row'][h], p], prior[z['bank_row'][h], p])
        if name != 'geometry':
            check(np.allclose(q, expit(m/.02), atol=1.e-10, rtol=0.), 'M61 alignment')
        weights = pi[h, p]
        diff = np.einsum('il,il->i', weights[i], q[i, :, a]-q[i, :, b])
        z[name+'_mixed'] = diff[mixed]
        pred = np.einsum('il,ila->ia', weights, q)
        error = (pred-(known == 0))**2
        top, logits, change = [], [], []
        for r, j in enumerate(z['bank_row']):
            theta = z[f'{parent}_theta_{z["fold"][r]}']
            delta, s = er.drops(w[j], z[parent+'_gate'][r], theta, pi[r])
            idx = np.flatnonzero(z['valid'][r])
            order = idx[np.argsort(-delta[idx], axis=0, kind='stable')[:4]].T
            top.append(order)
            logits.append(s)
            change.append(delta[order[:, 0], np.arange(34)])
        logits = np.array(logits)
        if name in ARMS:
            check(np.allclose(z[name], logits, atol=1.e-9, rtol=0.), 'drop replay')
        else:
            z[name] = logits
        z[name+'_top'] = np.array(top)
        z[name+'_drop'] = np.array(change)
        first = np.take_along_axis(truth, z[name+'_top'], 2)
        yes = z[name] >= 0.
        hit = first[:, :, 0] == 0
        y = z['active_block']
        flip = yes & (z[name]-z[name+'_drop'] < 0.)
        cases[name] = hit
        def counts(mask):
            return [int(((diff > 0.) & mask).sum()), int(((diff == 0.) & mask).sum()), int(mask.sum())]
        report[name] = dict(mixed=counts(mixed), all=counts(np.ones_like(mixed)),
                            by_history=[counts(mixed & (h[i] == j)) for j in range(len(y))],
                            point=[float(error[known == c].mean()) for c in (0, 1)],
                            errors=er.alarm_counts(yes, o), first=int(hit.sum()),
                            four=int((first == 0).any(2).sum()), joint=int((hit & yes).sum()),
                            absent=int((yes & y & ~(truth == 0).any(2)).sum()),
                            lost=[int((flip & k).sum()) for k in (y & hit, y & ~hit, ~y)])
    return report, cases, int((raw[mixed] > 0.).sum())

def transitions(z, hits, o):
    y, f, t = z['active_block'], o['fixed_block'][:39], o['contact'][:39]
    kind = np.select([y & ~f, y & f, ~y & f, t], [0, 1, 2, 4], default=3)
    records = {}
    for k in hits:
        changed = ((z['none'] >= 0.) != (z[k] >= 0.)) | (hits[k] != hits['none'])
        records[k] = [[int(i), int(a), int(kind[i, a]), float(z['none'][i, a]), float(z[k][i, a]),
                       int(z['none_top'][i, a, 0]), int(z[k+'_top'][i, a, 0]),
                       int(hits['none'][i, a]), int(hits[k][i, a])] for i, a in zip(*np.where(changed))]
    return records


def main(out, data, bank, owner, exposure, site, prev, margins):
    check(pinned(out, exposure) == eh.EXPOSURE, 'exposure')
    receipt = json.loads((exposure/'done.json').read_bytes())
    support = {}
    for arm in ('hy', 'geometry'):
        name = arm+'.npy'
        check(digest(exposure/name) == receipt['files'][name], 'weights')
        support[arm] = np.load(exposure/name, mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'fixed_block', 'contact')}
        ids, _ = hc.ae.ct.al.c.ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)), 'ids')
        index, valid = src['index'], src['valid']
        prior = src['source'].astype(float).mean(1)
        raw = eh.inputs(src)
    with ig.pp.artifact(out, prev, M66, 'physical.npz') as ref:
        z = {k: ref[k] for k in ('ids', 'active_block', 'fold', 'family', 'bank_row', 'valid')}
        for k in ('ids', 'active_block', 'fold', 'component'):
            check(np.array_equal(o[k][:39], z['family' if k == 'component' else k]), k)
        check(np.array_equal(z['valid'], valid[:39]), 'valid')
        with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
            for k in ('fold', 'component', 'contact'):
                check(np.array_equal(o[k][:39], sites[k]), k)
            truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None],
                                           sites['lower_m'], sites['upper_m'])
        fits, permutations = train(raw, support, prior, index, o, truth, z)
        for k in ('', '_gate', '_pi'):
            check(np.allclose(z['none'+k], ref['local'+k], atol=1.e-9, rtol=0.), 'M66 replay')
    with ig.pp.artifact(out, margins, ig.ev.M61, 'predictions.npz') as m:
        results, hits, mirror = evaluate(z, support, prior, truth, o, m['table'], m['margin'])
    changes = transitions(z, hits, o)
    curves = er.by_component(z, {k: z[k] for k in results})
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, prev=M66, exposure=eh.EXPOSURE,
         margins=ig.ev.M61, fits=fits, paths=results, curves=curves, mirror=mirror,
         family=z['family'].tolist(), folds=z['fold'].tolist(), permutations=permutations,
         changes=changes, scope='F3 development. Shared routes across actions. No permissions. '
         'Errors active only, both, fixed only, free, contact. Direction win/tie/total.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
