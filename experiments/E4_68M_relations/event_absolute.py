"""M71. Separate directional support from invariance to separated content."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from . import event_swap as s
from .event_swap import (bs, eh, er, hc, ig, ir, design, products, region_masks, motions,
                         weights, direct, mix_key, build, audit, save)
from .leverage import check, load, pinned, digest, seal, OWNER

PARENT = '6b15d9f9d0968ddb7981ff9432dd6921ac823411c328950bc9fae99a9528fe8f'
ARMS = ('full', 'positive', 'reverse', 'shuffled', 'static', 'shifted', 'pseudo')
FROZEN = dict(signed='full', plain='plain', geometry='geometry', **{'global': 'global'})
ALL = (*ARMS, 'roll', *FROZEN)


def objective(theta, x, y, pos, sep):
    loss, grad = s.objective(theta, x, y, pos)
    if sep is not None:
        # Symmetric logistic penalty. Subtract the constant at zero for reporting.
        u = sep@theta[-sep.shape[1]:]
        loss += (np.logaddexp(0., u) - .5*u).mean() - np.log(2.)
        grad[-sep.shape[1]:] += sep.T@(expit(u)-.5)/len(u)
    return loss, grad


def fit(features, y, pos, sep):
    x = features.reshape(-1, features.shape[-1])
    opt = minimize(objective, np.zeros(x.shape[1]), args=(x, y.ravel(), pos, sep),
                   method='L-BFGS-B', jac=True,
                   options=dict(maxiter=600, maxcor=20, gtol=1.e-8, ftol=1.e-13))
    err = float(abs(opt.jac).max())
    check(opt.success and err < 1.e-6, str((opt.message, opt.nit, err)))
    return opt.x, [int(opt.nit), err, float(opt.fun)]


def margins(fixed):
    # Rows: original and alternative readout commands. Columns: P and N.
    px, nx = fixed[:, 0].T
    py, ny = fixed[:, 1].T
    return px-np.maximum.reduce([abs(nx), abs(py), abs(ny)])


def alternatives(command, h, loc, alt, coef, left, right, real, cross):
    c = command[h, [loc, alt]]@coef
    v = left@c.T-right@c.T
    fixed = (real.sum(0)@v).T
    cells = (cross.sum(0)@v).reshape(2, 2, 2).transpose(0, 2, 1)
    return fixed, cells


def fit_fold(f, prior, z, raw, swaps, alt, masks, act, fake):
    native, frames, pooled, geom, external = raw
    a, g = frames[f]
    h, x, k, _ = swaps.T
    real, placebo, good, cross = weights(a, swaps, masks, alt)
    tr = z['fold'][:39] != f
    te = ~tr
    ext = z['fold'][39:] == f
    train = tr[h]
    test = ~train
    check(np.array_equal(train, tr[k]) and not np.intersect1d(
        z['family'][:39][tr], z['family'][z['fold'] == f]).size, 'swap split')
    aux = {}
    for j in (0, 1):
        b = direct(native[j], h, k, real)
        aux[j] = b
    b = direct(native[0], h, k, placebo)
    aux['shuffled'] = b
    pair_rows = np.flatnonzero(test)
    alt_rows = np.flatnonzero(test[good])
    def save_rows(key, row, value, count):
        z.setdefault(key, np.zeros((count, *value.shape[1:]), dtype=value.dtype))[row] = value
    save_rows('mass', test, real[test].sum(-1), len(h))
    save_rows('cross_mass', alt_rows, cross[alt_rows].sum(-1), len(good))
    for name in ALL:
        j = mix_key(name)
        command = fake if name == 'pseudo' else act
        if name == 'static':
            command = act[..., :1]
        region = pooled[f][j]
        test_region = external[j][ext]
        if name == 'geometry':
            region, test_region = region[..., :0], test_region[..., :0]
        feature = products(command[:39], region)
        design_x, norm = design(g, feature, tr)
        if name == 'roll':
            norm = z[f'full_norm_{f}']
            theta = z[f'full_coef_{f}']
        elif name in FROZEN:
            src = FROZEN[name]
            check(np.allclose(norm, prior[f'{src}_norm_{f}'], rtol=1.e-12, atol=1.e-12), 'scale')
            theta = prior[f'{src}_coef_{f}']
        else:
            v = aux['shuffled' if name == 'shuffled' else j]
            m = command[h[train], x[train]]
            pos = products(m, v[train, 0])/norm[-1]
            sep = None if name == 'positive' else products(m, v[train, 1])/norm[-1]
            if name == 'reverse':
                pos = -pos
            theta, diag = fit(design_x[tr], z['active_block'][:39][tr], pos, sep)
            z[f'{name}_coef_{f}'] = theta
            z[f'{name}_norm_{f}'] = norm
            z[f'{name}_diag_{f}'] = np.array(diag)
            print(f, name, diag, flush=True)
        width = g.shape[-1]
        intercept = theta[0]
        gcoef = theta[1:width+1]/(norm[width:-1]*np.sqrt(width))
        coef = theta[width+1:].reshape(command.shape[-1], -1)/norm[-1]
        def apply(geo, reg, motion):
            return intercept+(geo-norm[:width])@gcoef+np.einsum('had,had->ha', motion@coef, reg)
        score = apply(g, region, command[:39])
        if name != 'roll':
            check(np.allclose(design_x@theta, score, atol=1.e-9, rtol=0.), 'replay')
        save_rows(name, np.flatnonzero(te), score[te], len(act))
        save_rows(name, 39+np.flatnonzero(ext), apply(geom[ext], test_region, command[39:][ext]), len(act))
        # A score at every valid site, before pooling. Never use a label to nominate.
        for i in np.flatnonzero(te):
            if name == 'geometry':
                local = np.zeros_like(a[i])
            elif name == 'global':
                # The per-history global contribution is constant at every site.
                local = np.broadcast_to((command[i]@coef*region[i]).sum(-1), a[i].shape)
            else:
                local = native[j][i]@(command[i]@coef).T*a[i]
                check(np.allclose(local.sum(0), score[i]-intercept-(g[i]-norm[:width])@gcoef,
                                  atol=1.e-9, rtol=0.), 'site sum')
            if name in ('geometry', 'global'):
                top = np.full(34, -1)
            else:
                top = np.where(local.max(0) > 0., local.argmax(0), -1)
            save_rows(name+'_top', np.array([i]), top[None], 39)
        # Intervention freezes centering and both branches of the explicit weighting.
        gap = score[h, x]-score[k, x]
        save_rows(name+'_gap', test, gap[test], len(h))
        response = np.zeros((len(pair_rows), 2))
        fixed = np.zeros((len(alt_rows), 2, 2))
        cells = np.zeros((len(alt_rows), 2, 2, 2))
        if name not in ('geometry', 'global'):
            for l, i in enumerate(pair_rows):
                lh, rh, j0 = h[i], k[i], x[i]
                v = command[lh, j0]@coef
                left, right = native[j][lh]@v, native[j][rh]@v
                response[l] = real[i].sum(0)@(left-right)
                delta = real[i, 0]@(right-left)
                reverse = real[i, 1]@(left-right)
                after = (score[lh, j0]+delta)-(score[rh, j0]+reverse)
                check(np.allclose(gap[i]-after, response[l], atol=1.e-9, rtol=0.), 'swapped gap')
            for l, idx in enumerate(alt_rows):
                i = good[idx]
                fixed[l], cells[l] = alternatives(command, h[i], x[i], alt[i], coef,
                                                  native[j][h[i]], native[j][k[i]], real[i], cross[idx])
        save_rows(name+'_fixed', alt_rows, fixed, len(good))
        save_rows(name+'_response', test, response, len(h))
        save_rows(name+'_cells', alt_rows, cells, len(good))
    return dict(fold=f, train=int(tr.sum()), train_pairs=int(train.sum()),
                rank=np.linalg.svd(act[:39][tr].reshape(-1, 4), compute_uv=False).tolist(),
                contrast=np.linalg.svd((act[h[good], x[good], 1:]-act[h[good], alt[good], 1:])[train[good]],
                                       compute_uv=False).tolist())


def measure(z, swaps, good, truth, o):
    report = {}
    group = z['family'][swaps[:, 0]]
    for name in ALL:
        fixed = z[name+'_fixed']
        check(np.allclose(fixed[:, 0], z[name+'_response'][good], atol=1.e-9, rtol=0.), 'original dose')
        hit = z[name+'_top']
        tags = np.take_along_axis(truth, np.maximum(0, hit[..., None]), 2)[..., 0]
        yes = z[name][:39] >= 0.
        positive = (tags == 0) & (hit >= 0)
        vals = audit(z[name+'_gap'], z[name+'_response'], z[name+'_cells'], group, good)
        vals['dose'] = s.stats(margins(fixed), group[good])
        vals['frozen_joint'] = int((positive & (z['plain'][:39] >= 0.)).sum())
        vals['negative_both'] = int((z[name+'_response'] < -1.e-10).all(1).sum())
        vals.update(first=int(positive.sum()), joint=int((positive & yes).sum()),
                    errors=er.alarm_counts(yes, o), no_nomination=int((hit < 0).sum()))
        report[name] = vals
    check(np.max(np.abs(z['static_cells'][:, :, 0]-z['static_cells'][:, :, 1])) < 1.e-10,
          'static action dependency')
    t = z['static_fixed']
    check(np.max(np.abs(t[:, 0]-t[:, 1])) < 1.e-10, 'static fixed')
    return report

def main(out, data, bank, owner, exposure, site, moment, train, taps, previous, cap, *batches):
    torch.set_num_threads(3)
    check(pinned(out, exposure) == eh.EXPOSURE and pinned(out, train) == ir.PINS['fit']
          and pinned(out, taps) == bs.CACHE, 'upstream')
    pins = json.loads((train/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    check(digest(exposure/'geometry.npy') ==
          json.loads((exposure/'done.json').read_bytes())['files']['geometry.npy'], 'geometry')
    geo = np.load(exposure/'geometry.npy', mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'linked',
                                     'fixed_block', 'contact', 'y')}
        ids, public = ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)), 'ids')
        index, valid = src['index'], src['valid']
    aux = np.flatnonzero(~o['linked'])
    rows = np.r_[np.arange(39), aux]
    check(len(aux) == 89 and not np.intersect1d(o['component'][aux], o['component'][:39]).size,
          'transfer isolation')
    for key in ('z', 'rgb', 'pose'):
        endpoint = public[key][:39, 48]
        check(np.array_equal(endpoint, endpoint[::3].repeat(3, 0)), key)
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
        for k in ('fold', 'component', 'contact'):
            check(np.array_equal(o[k][:39], sites[k]), k)
        truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None], sites['lower_m'], sites['upper_m'])
        swaps = sites['swap']
    h, x, k, other = swaps.T
    action = public['action'][ids[rows]]
    check(len(h) == 90 and np.array_equal(x, other) and (h//3 == k//3).all() and
          (action[h] == action[k]).all() and (o['fold'][h] == o['fold'][k]).all() and
          o['active_block'][h, x].all() and not o['y'][k, x].any(), 'paired action')
    masks = region_masks(truth[h, x], truth[k, x], swaps)
    free = ~o['y'] & ~o['contact']
    alt = np.array([bs.material_exchange.alternative(action[l], free[l] & free[r], j)
                    for l, j, r, _ in swaps])
    good = np.flatnonzero(alt >= 0)
    check(len(good) == 58, 'alternate coverage')
    act, fake = motions(action), motions(action, True)
    check((fake[h] == fake[k]).all(), 'pseudo order')
    z = dict(rows=rows, ids=ids[rows], fold=o['fold'][rows], family=o['component'][rows],
             active_block=o['active_block'][rows], swaps=swaps, alt=alt, fake=fake, act=act)
    raw = build(geo, index, valid, rows, o['fold'], ids, taps, cap, batches)
    with ig.pp.artifact(out, previous, PARENT, 'physical.npz') as prior:
        for key in z:
            check(np.array_equal(z[key], prior[key]), 'identity '+key)
        details = [fit_fold(f, prior, z, raw, swaps, alt, masks, act, fake) for f in range(4)]
        for name, src in FROZEN.items():
            for suffix in ('', '_gap', '_response', '_cells', '_top'):
                check(np.allclose(z[name+suffix], prior[src+suffix], atol=1.e-9, rtol=0.),
                      'M70 replay '+name+suffix)
    check(all(np.isfinite(v).all() for v in z.values()), 'complete')
    paths = measure(z, swaps, good, truth, o)
    with ig.pp.artifact(out, moment, eh.M64, 'predictions.npz') as m64:
        state = {k: m64[k] for k in (*o, 'group', 'base', 'pre', 'coverage')}
        check(all(np.array_equal(state[k], o[k][aux]) for k in o), 'transfer rows')
        scores = {k: z[k][39:] for k in ALL}
        scores.update({'m64_'+k: m64[k] for k in ('gate', 'motion', 'geometry')})
    transfer = ig.evaluate(state, scores, action[39:])
    for k in scores:
        z['quota_'+k] = state['quota_'+k]
    transfer['micron'] = s.es.equal_length(state, action[39:], scores)
    curves = dict(f3=er.by_component(dict(family=z['family'][:39], active_block=z['active_block'][:39]),
                                     {k: z[k][:39] for k in ALL}),
                  transfer=er.by_component(dict(family=z['family'][39:], active_block=z['active_block'][39:]),
                                           scores))
    cases = [[int(i), int(j), int(l), int(group), float(s), float(p), float(n), float(baseline)]
             for (i, j, l, _), group, s, (p, n), baseline in zip(
                 swaps, z['family'][h], z['full_gap'], z['full_response'], z['plain_gap'])]
    fits = {name: [z[f'{name}_diag_{f}'].tolist() for f in range(4)] for name in ARMS}
    interventions = {
        name: dict(gap=z[name+'_gap'].tolist(), response=z[name+'_response'].tolist(),
                   fixed=z[name+'_fixed'].tolist()) for name in ALL}
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, train=ir.PINS['fit'], exposure=eh.EXPOSURE,
         moment=eh.M64, previous=PARENT, alternates=good.tolist(), interventions=interventions,
          taps=bs.CACHE, pins=pins, details=details, fits=fits, paths=paths, curves=curves,
         transfer=transfer, cases=cases, shuffled=int((masks[:, 0] != masks[:, 2]).sum()),
         eligible=int((z['mass'].min((1, 2)) > 0.).sum()),
         cross=int((z['cross_mass'].min((1, 2)) > 0.).sum()),
         pseudo=int((act[:39] != fake[:39]).any(-1).sum()),
         scope='Development only. Fixed end features, interventions edit centered content. '
               'Geometry and global predict scores only. No physical intervention.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
