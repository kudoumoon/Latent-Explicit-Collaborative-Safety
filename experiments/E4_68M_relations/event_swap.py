"""M70. Learn intervention contrasts on raw historical HY states at the shared endpoint."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from . import event_split as es, indirect_read as ir, core_taps, binding_swap as bs
from .leverage import check, load, pinned, digest, seal, OWNER
from .signature_targets import save

ig, eh, hc, er = es.ig, es.eh, es.hc, es.er
ARMS = ('full', 'plain', 'reverse', 'shuffled', 'static', 'global', 'shifted', 'pseudo', 'geometry')
ALL = (*ARMS, 'roll')


def motions(action, pseudo=False):
    x = action.astype(float).copy()
    if pseudo:
        # Each equal-length bucket shares a permutation across the three histories.
        for i, row in enumerate(x):
            # Reinitialize per history so identical motion banks use identical pseudo-actions.
            rng = np.random.default_rng(7003)
            norm = np.linalg.norm(row, axis=1)
            unseen = set(range(2, len(row)))
            while unseen:
                j = min(unseen)
                group = sorted(k for k in unseen if abs(norm[k]-norm[j]) <= 1.e-6)
                unseen.difference_update(group)
                if len(group) > 1:
                    order = rng.permutation(group)
                    x[i, order] = row[np.roll(order, 1)]
        check(np.max(np.abs(np.linalg.norm(x, axis=2)-np.linalg.norm(action.astype(float), axis=2)))
              <= 1.e-6, 'pseudo length')
    return np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=-1)


def region_masks(t, u, swaps):
    # Known active locations only. No uncertain or background labels in either subset.
    pos = (t == 0) & (u == 1)
    neg = (t == 1) & (u == 1)
    perm = pos.copy()
    for i, (h, a, k, _) in enumerate(swaps):
        valid = pos[i] | neg[i]
        perm[i, valid] = np.random.default_rng([7001, int(h), int(a), int(k)]).permutation(pos[i, valid])
    return np.stack([pos, neg, perm, (pos | neg) & ~perm], axis=1)


def balance(mass):
    """For each receiving history, match all requested regional masses."""
    total = mass.sum(-1, keepdims=True)
    shared = total.min(axis=-2, keepdims=True)
    factor = np.divide(shared, total, out=np.zeros_like(total), where=total > 0.)
    return mass*factor


def weights(a, swaps, masks, alt):
    h, x, k, _ = swaps.T
    base = a[h, :, x], a[k, :, x]
    per = np.stack(base, 1)[:, :, None]*masks[:, None]
    real = balance(per[:, :, :2])
    placebo = balance(per[:, :, 2:])
    good = np.flatnonzero(alt >= 0)
    b = alt[good]
    other = np.stack([a[h[good], :, b], a[k[good], :, b]], 1)[:, :, None]*masks[good, None, :2]
    cross = balance(np.concatenate([per[good, :, :2], other], axis=2))
    return real, placebo, good, cross


def pair_maps(v, valid):
    out = np.zeros_like(v)
    out[valid] = np.roll(v[valid], valid.sum()//2, 0)
    return out


def project(a, hidden, valid):
    mean = hidden[valid].mean(0)
    x = hidden-mean
    moved = pair_maps(x, valid)
    return x, moved, (a.T@x, a.T@moved, a.sum(0)[:, None]*mean)


def products(action, local):
    return (action[..., None]*local[..., None, :]).reshape(*local.shape[:-1], -1)


def direct(regional, h, k, weights):
    out = []
    for i, (j, l) in enumerate(zip(h, k)):
        both = weights[i].sum(0)
        keep = both.any(0)
        out.append(both[:, keep]@(regional[j][keep]-regional[l][keep]))
    return np.array(out)


def design(g, x, tr):
    mu = g[tr].mean((0, 1))
    sd = g[tr].std((0, 1))
    check((sd > 0.).all(), 'zero geometry variation')
    base = (g-mu)/(sd*np.sqrt(g.shape[-1]))
    scale = float(np.sqrt(np.mean(np.sum(x[tr]**2, axis=-1)))) if x.shape[-1] else 1.
    check(scale > 0., 'zero content norm')
    feature = np.concatenate([np.ones((*g.shape[:2], 1)), base, x/scale], axis=-1)
    return feature, np.r_[mu, sd, scale]


def objective(t, x, y, diff):
    v = x@t
    g = x.T@(expit(v)-y)/len(y)
    loss = np.mean(np.logaddexp(0., v)-v*y)
    if diff is not None:
        u = diff@t[-diff.shape[1]:]
        loss += np.logaddexp(0., -u).mean()
        g[-diff.shape[1]:] -= diff.T@expit(-u)/len(u)
    g[1:] += .001*t[1:]
    return loss+.0005*(t[1:]@t[1:]), g


def fit(features, y, diff):
    x = features.reshape(-1, features.shape[-1])
    opt = minimize(objective, np.zeros(x.shape[1]), args=(x, y.ravel(), diff),
                   method='L-BFGS-B', jac=True,
                   options=dict(maxiter=600, maxcor=20, gtol=1.e-8, ftol=1.e-13))
    err = float(abs(opt.jac).max())
    check(opt.success and err < 1.e-6, str((opt.message, opt.nit, err)))
    return opt.x, [int(opt.nit), err, float(opt.fun)]


def geometry(w):
    # Blind to history labels and HY. All paths carry identical mass.
    s = w.mean(1)
    a = s/(1.+s.sum(0))
    g = np.concatenate([np.log1p(w.sum(0)), w.max(0)], axis=0).T
    return a, g


def hidden(buf):
    check(ir.wb.TAPS[-1] == 48 and buf.dtype == ir.wb.DT, 'input dtype or slot')
    v = buf[-1].float().reshape(1560, 3, 2048)
    return torch.nn.functional.layer_norm(v, (2048,)).reshape(1560, -1).double().numpy()


def build(geo, index, valid, rows, fold, ids, taps, capt, batches):
    # F3 training features use all histories under one common front-end fold at a time.
    native, maps, pooled, frames = [], [], [], []
    meta = json.loads((taps/'done.json').read_bytes())
    for i in range(39):
        name = f'{i:03d}.pt'
        native.append(hidden(core_taps.read(taps/name, meta['files'][name], meta['shape'][1:])))
    means = [native[i][valid[i]].mean(0) for i in range(39)]
    for f in range(4):
        bank = eh.selection(index, np.arange(39), fold, f, True)
        check((index[bank, 1] == f).all(), 'training front end')
        a, g = map(np.array, zip(*(geometry(geo[j]) for j in bank)))
        if f == 0:
            for i in range(39):
                x, moved, _ = project(a[i], native[i], valid[i])
                native[i] = x
                maps.append(moved)
        blocks = []
        for i in range(39):
            blocks.append((a[i].T@native[i], a[i].T@maps[i],
                           a[i].sum(0)[:, None]*means[i]))
        pooled.append(tuple(map(np.array, zip(*blocks))))
        frames.append((a, g))
    other = rows[39:]
    bank = eh.selection(index, other, fold, None, False)
    check(np.array_equal(index[bank], np.column_stack([other, fold[other]])), 'transfer model')
    external, geom = [], []
    for n, (h, buf) in enumerate(ir.stream(ids[other], (capt, *batches))):
        check(h == ids[other[n]], 'raw row')
        a, g = geometry(geo[bank[n]])
        external.append(project(a, hidden(buf[0]), valid[other[n]])[-1])
        geom.append(g)
        if n % 15 == 0:
            print('transfer', n+1, flush=True)
    check(len(external) == 89, 'transfer')
    return (native, maps), frames, pooled, np.array(geom), tuple(map(np.array, zip(*external)))

def stats(values, group):
    macro = np.array([values[group == k].mean() for k in np.unique(group)])
    return [float(values.mean()), float(macro.mean()), int((values > 1.e-10).sum()),
            int((values < -1.e-10).sum()), int((macro > 1.e-10).sum()), len(macro),
            float(np.min((macro.sum()-macro)/(len(macro)-1))),
            float(np.max((macro.sum()-macro)/(len(macro)-1)))]


def audit(s, d, cells, group, good):
    dp, dn = d.T
    def outcome(q):
        return [int((s > 0.).sum()), int((s-q > 0.).sum()), int(((s > 0.) & (s-q <= 0.)).sum()),
                int(((s <= 0.) & (s-q > 0.)).sum())]
    px, nx = cells[:, 0, 0].T
    py, ny = cells[:, 1, 1].T
    diff = cells[..., 0]-cells[..., 1]
    return dict(pos=stats(dp, group), neg=stats(dn, group), contrast=stats(dp-dn, group),
                strict=stats(dp-abs(dn), group), changed_pos=outcome(dp), changed_neg=outcome(dn),
                crossed=stats(diff[:, 0, 0]-diff[:, 0, 1], group[good]),
                alternate=stats(px-abs(py), group[good]),
                select=stats(px-np.maximum.reduce([abs(nx), abs(py), abs(ny)]), group[good]))


def mix_key(name):
    return 1 if name in ('shifted', 'roll') else 2 if name == 'global' else 0


def fit_fold(f, o, z, raw, truth, swaps, alt, masks, act, fake):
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
        aux[j] = b[:, 0]-b[:, 1]
    b = direct(native[0], h, k, placebo)
    aux['shuffled'] = b[:, 0]-b[:, 1]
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
        d = None
        if name not in ('plain', 'geometry', 'global', 'roll'):
            v = aux['shuffled' if name == 'shuffled' else j]
            d = products(command[h[train], x[train]], v[train])/norm[-1]
            if name == 'reverse':
                d = -d
        if name == 'roll':
            norm = z[f'full_norm_{f}']
            theta = z[f'full_coef_{f}']
        else:
            theta, diag = fit(design_x[tr], z['active_block'][:39][tr], d)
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
                c = command[h[i], [x[i], alt[i]]]@coef
                v = native[j][h[i]]@c.T-native[j][k[i]]@c.T
                cells[l] = (cross[idx].sum(0)@v).reshape(2, 2, 2).transpose(0, 2, 1)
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
        hit = z[name+'_top']
        tags = np.take_along_axis(truth, np.maximum(0, hit[..., None]), 2)[..., 0]
        yes = z[name][:39] >= 0.
        positive = (tags == 0) & (hit >= 0)
        vals = audit(z[name+'_gap'], z[name+'_response'], z[name+'_cells'], group, good)
        vals.update(first=int(positive.sum()), joint=int((positive & yes).sum()),
                    errors=er.alarm_counts(yes, o), no_nomination=int((hit < 0).sum()))
        report[name] = vals
    check(np.max(np.abs(z['static_cells'][:, :, 0]-z['static_cells'][:, :, 1])) < 1.e-10,
          'static action dependency')
    return report

def main(out, data, bank, owner, exposure, site, moment, train, taps, cap, *batches):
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
    details = [fit_fold(f, o, z, raw, truth, swaps, alt, masks, act, fake) for f in range(4)]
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
    transfer['micron'] = es.equal_length(state, action[39:], scores)
    curves = dict(f3=er.by_component(dict(family=z['family'][:39], active_block=z['active_block'][:39]),
                                     {k: z[k][:39] for k in ALL}),
                  transfer=er.by_component(dict(family=z['family'][39:], active_block=z['active_block'][39:]),
                                           scores))
    cases = [[int(i), int(j), int(l), int(group), float(s), float(p), float(n), float(baseline)]
             for (i, j, l, _), group, s, (p, n), baseline in zip(
                 swaps, z['family'][h], z['full_gap'], z['full_response'], z['plain_gap'])]
    fits = {name: [z[f'{name}_diag_{f}'].tolist() for f in range(4)] for name in ARMS}
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, train=ir.PINS['fit'], exposure=eh.EXPOSURE,
         moment=eh.M64, taps=bs.CACHE, pins=pins, details=details, fits=fits, paths=paths, curves=curves,
         transfer=transfer, cases=cases, shuffled=int((masks[:, 0] != masks[:, 2]).sum()),
         eligible=int((z['mass'].min((1, 2)) > 0.).sum()),
         cross=int((z['cross_mass'].min((1, 2)) > 0.).sum()),
         pseudo=int((act[:39] != fake[:39]).any(-1).sum()),
         scope='Development only. Fixed end features, interventions edit centered content. '
               'Geometry and global predict scores only. No physical intervention.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
