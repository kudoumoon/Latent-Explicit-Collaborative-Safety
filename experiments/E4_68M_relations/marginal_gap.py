"""M61. OUT DATA ADDRESS BANK TRANSFER DENSITY OWNER SITE CHALLENGE PREF ECHO M60."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, softmax
import torch

from . import motion_set as ms
from .leverage import check, digest, load, seal, OWNER
from .signature_targets import save

pp, hc, es = ms.pp, ms.hc, ms.es
M60 = '79babc52f0091460c50294bedf2a1e49005b4468e8574d61345815dc6fcc1b8f'
MODES = ('prior', 'echo', 'motion', 'full', 'shift', 'clock')


def clearance(paths, actions):
    sh = hc.ae.ct.ch.sh
    basis = sh.motion_basis(actions)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    y = 2*paths[0, 0]-paths
    result = []
    for path in y:
        seq = []
        for j, (a, b) in enumerate(zip(sh.sweep.TIMES, sh.sweep.TIMES[1:])):
            d, _ = sh.sweep._piece(path[j]@frame, path[j+1]@frame, actions@basis, a, b,
                                   True, False, False)
            seq.append(np.sqrt(d)-sh.RADIUS)
        result.append(np.minimum.reduce(seq))
    return np.stack(result, 1)


def margins(data, table, cache, ch, pointers, hit):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    obs = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    bank = cache['hy_offset']
    blocks = []
    for j, (i, f) in enumerate(cache['index']):
        loc = table[(table[:, 0] == i) & (table[:, 1] == f), 2]
        if len(loc):
            path = hc.history(obs.point[i, loc], bank[j][:, loc].astype(float))
            blocks.append(-.001-clearance(path, obs.action[i]))
    margin = np.concatenate(blocks)
    check(np.isfinite(margin).all() and np.array_equal(margin[:len(hit)] > 0., hit), 'F3 signs')
    candidate = margin[pointers[ch['back']], :, ch['pairs'][:, 1]]
    check(np.array_equal(candidate > 0., ch['segments'].any(1).T), 'M57 signs')
    return margin


def scale_for(margin, y, w):
    def fun(s):
        return float((w*(expit(margin/s).mean(1)-y)**2).sum())
    res = minimize_scalar(fun, bounds=(.001, .3), method='bounded', options={'xatol': 1e-10})
    check(res.success, 'scale')
    return float(min((res.x, .001, .3), key=fun))


def fit(x, relation, y, w, test):
    c, s = x.mean(0), x.std(0)
    s[s < 1.e-10] = 1.
    design = np.column_stack([np.ones(len(x)), (x-c)/s])
    opt = minimize(ms.objective, np.zeros(4*design.shape[1]), args=(design, relation, y, w),
                   method='L-BFGS-B', jac=True, options=dict(maxiter=600, maxcor=32,
                                                           gtol=1.e-8, ftol=1.e-13))
    grad = float(np.abs(opt.jac).max())
    check(opt.success and grad < 1.e-5, str((opt.message, opt.nit, grad)))
    coef = opt.x.reshape(4, -1)
    scores = np.column_stack([np.ones(len(test)), (test-c)/s])@coef.T
    return softmax(scores, axis=1), [int(opt.nit), float(opt.fun), grad], (c, s, coef)


def learn(inputs, margins, clean, prior):
    table, hit, fields, truth, test, pointers = inputs
    check(np.array_equal(table, clean['table']) and np.array_equal(table[test], prior['table']),
          'frozen folds')
    fields[0] = clean['clean']
    h, k, p = table.T
    z = dict(table=table[test], lookup=np.cumsum(test)[pointers]-1, margin=margins[test])
    scales, fits = [], {m: [] for m in MODES}
    for f in range(4):
        train = np.where((k == f) & ~test)[0]
        y = truth[h[train], :, p[train]]
        take, w = ms.weights(hit[train], y, h[train])
        rows = train[take]
        labels = (y[take] == 0).astype(float)
        scale = scale_for(margins[rows], labels, w)
        scales.append(scale)
        rel = expit(margins[rows]/scale)
        for mode in MODES:
            if mode == 'clock':
                x = np.column_stack((fields[0][:, 1], fields[1], fields[2]))
            else:
                x = pp.features(mode, *fields)
            q, log, params = fit(x[rows], rel, labels, w, x[(k == f) & test])
            fits[mode].append(log)
            z.setdefault(mode+'_w', np.empty((test.sum(), 4)))[k[test] == f] = q
            for key, a in zip(('center', 'scale', 'coef'), params):
                z[f'{mode}_{f}_{key}'] = a
    z['scales'] = np.asarray(scales)
    for name in ('rank_echo', 'set_echo', 'set_full', 'rank_full', 'set_motion'):
        z['old_'+name+'_w'] = softmax(prior[name+'_scores'], axis=1)
    for i, m in enumerate(pp.LAWS):
        z[m+'_w'] = np.broadcast_to(np.eye(4)[i], (test.sum(), 4))
    z['uniform_w'] = np.full((test.sum(), 4), .25)
    return z, fits


def replay(z, ch, old, ctx):
    read, _ = es.sparse_reader(ch, old, ctx)
    idx = z['lookup'][ch['back']]
    raw = z['margin'][idx, :, ch['pairs'][:, 1]]
    rel = expit(raw/z['scales'][z['table'][idx, 1], None])
    z.update(ids=ch['ids'], pairs=ch['pairs'], base=ch['base'])
    for key in [k[:-2] for k in z if k.endswith('_w')]:
        r = np.einsum('il,il->i', z[key+'_w'][idx], rel)
        drop = r < .5
        z[key+'_drop'] = drop
        z[key+'_risk'], alarm = read(drop)
        check((alarm <= z['base']).all(), 'alarm bounds')
        if key == 'base':
            check(not drop.any() and np.array_equal(alarm, z['base']), 'mirror replay')
        z[key] = alarm


def contrasts(y, m):
    i, a, b = np.where((y[:, :, None] == 0) & (y[:, None] == 1))
    u, v = m[i, :, a], m[i, :, b]
    high, low = (u > v).any(1), (u < v).any(1)
    kind = high.astype(int)+2*low.astype(int)
    a1, b1 = u > 0, v > 0
    high, low = (a1 & ~b1).any(1), (~a1 & b1).any(1)
    binary = high.astype(int)+2*low.astype(int)
    unanimous = (a1.all(1) | ~a1.any(1)) & (binary == 0)
    return i, a, b, kind, binary, unanimous


def swaps(h, w, relation, y, order):
    """Exact off-diagonal donor averages over other active sites of one history."""
    i, a, b, kind = order[:4]
    counts = np.zeros(8)
    rows = []
    for history in np.unique(h):
        ix = np.where(h == history)[0]
        n = len(ix)
        if n == 1:
            continue
        q = w[ix]
        r = relation[ix]
        t = y[ix]
        mean = (q.sum(0)-q)/(n-1)
        second = (q.T@q-np.einsum('ij,ik->ijk', q, q))/(n-1)
        mu = np.einsum('ij,ija->ia', mean, r)
        actual = np.einsum('ij,ija->ia', q, r)
        variance = np.einsum('ijk,ija,ika->ia', second, r, r)-mu**2
        check(variance.min() >= -1e-10, 'second moment')
        known = t < 2
        avg = (mu-(t == 0))**2
        sse = ((actual-(t == 0))**2)[known].sum()
        sel = (h[i] == history) & (kind == 3)
        x = np.searchsorted(ix, i[sel])
        diff = r[x, :, a[sel]]-r[x, :, b[sel]]
        delta = diff@q.T
        native = delta[np.arange(len(x)), x].copy()
        delta[np.arange(len(x)), x] = np.nan
        flip = ((delta > 0) & (native[:, None] < 0)) | ((delta < 0) & (native[:, None] > 0))
        row = [known.sum(), sse, (avg+variance)[known].sum(), avg[known].sum(), len(x),
               (native > 0).sum(), (delta > 0).sum()/(n-1), flip.any(1).sum()]
        counts += row
        rows.append([int(history), *map(float, row)])
    return dict(total=counts.tolist(), histories=rows)


def score(z, truth, component):
    idx = np.flatnonzero(z['table'][:, 0] < 39)
    h, _, p = z['table'][idx].T
    use = idx[truth[h, 0, p] < 3]
    h, f, p = z['table'][use].T
    y, m = truth[h, :, p], z['margin'][use]
    known = y < 2
    check(len(h) == 4065 and known.sum() == 137839, 'point labels')
    rel = expit(m/z['scales'][f, None, None])
    order = contrasts(y, m)
    i, a, b, kind, binary, common = order
    table = np.bincount(4*binary+kind, minlength=16).reshape(4, 4)
    result = {}
    for key in [k[:-2] for k in z if k.endswith('_w')]:
        w = z[key+'_w'][use]
        check(np.allclose(w.sum(1), 1.) and (w >= 0).all(), 'weight simplex')
        prob = np.einsum('il,ila->ia', w, rel)
        loss = (prob-(y == 0))**2
        # Compare weighted differences to avoid cancellation between two near-ones.
        diff = np.einsum('ij,ij->i', w[i], rel[i, :, a]-rel[i, :, b])
        rows = np.column_stack([np.bincount(h, weights=x.sum(1), minlength=39)
                                for x in ((y == 0) & (prob < .5), (y == 1) & (prob >= .5),
                                          known, loss*known)])
        groups = {}
        for name, sel in [('mixed', kind == 3), ('identical', binary == 0),
                          ('same_mixed', (binary == 0) & ~common), ('reverse', binary == 2),
                          ('incomparable', binary == 3), ('proper', binary == 1)]:
            groups[name] = [int(sel.sum()), int((diff[sel] > 0).sum()),
                            int((diff[sel] == 0).sum())]
        result[key] = dict(totals=rows.sum(0).tolist(), histories=rows.tolist(), pairs=groups,
                           rounded=int(((prob[i, a] == prob[i, b]) & (diff != 0)).sum()),
                           swaps=swaps(h, w, rel, y, order))
    raw = []
    for j in range(4):
        d = m[i, j, a]-m[i, j, b]
        raw.append([int((d[kind == 3] > 0).sum()), int((d[binary == 0] > 0).sum()),
                    int(((d != 0) & (rel[i, j, a] == rel[i, j, b])).sum())])
    return dict(models=result, joint=table.tolist(), common=int(common.sum()), raw=raw,
                edge=int((m == 0).sum()), component=component.tolist(), scales=z['scales'].tolist())


def main(out, data, address, bank, transfer, density, owner, site, challenge, pref, echo, m60):
    torch.set_num_threads(3)
    with (load(out, address, hc.ADDRESS) as old, load(out, bank, hc.sc.gf.BANK) as cache,
          load(out, transfer, hc.ae.ct.PINS['fit']) as ref,
          pp.artifact(out, site, pp.SITE, 'sites.npz') as loc,
          pp.artifact(out, challenge, pp.CHALLENGE, 'predictions.npz') as ch,
          pp.artifact(out, pref, es.PREF, 'predictions.npz') as prev,
          pp.artifact(out, echo, ms.ECHO, 'stable.npz') as clean,
          pp.artifact(out, m60, M60, 'predictions.npz') as prior):
        inputs = es.bank_inputs(data, old, cache, loc, ch, prev)
        m = margins(data, inputs[0], cache, ch, inputs[-1], inputs[1])
        z, fits = learn(inputs, m, clean, prior)
        component = loc['component']
        replay(z, ch, old, hc.ae.ct.sc.sw.context(out, ref, density, old))
    files = {'predictions.npz': save(out, 'predictions.npz', **z)}
    points = score(z, inputs[3], component)
    with load(out, owner, OWNER) as o:
        panel = pp.score_panel(z, o)
    seal(out, files=files, script=digest(Path(__file__)), address=hc.ADDRESS, bank=hc.sc.gf.BANK,
         owner=OWNER, transfer=hc.ae.ct.PINS['fit'], density=hc.ae.ct.al.transfer.PINS['density'],
         site=pp.SITE, challenge=pp.CHALLENGE, pref=es.PREF, echo=ms.ECHO, prior=M60, fits=fits, points=points,
         panel=panel, scope='Development only. History: missing, spurious, known, SSE. Swap: known, '
         'SSE original, donor, mean, mixed pairs, wins, mean donor wins, flippable.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
