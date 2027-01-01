"""M60. OUT DATA ADDRESS BANK TRANSFER DENSITY OWNER SITE CHALLENGE PREF ECHO.
One shared vector per source, many candidate-dependent consequence sets.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from scipy.optimize import minimize

from . import echo_swap as es
from .leverage import check, digest, load, seal, OWNER
from .signature_targets import save

pp, hc = es.pp, es.hc
ECHO = '4800dcd3d7e116424e51d7f7676d4d97d0aebe17d561ad6feb86aa6312ed7dec'
MODELS = ('prior', 'echo', 'offtime', 'motion', 'full', 'shift')
MASKS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(int)


def weights(hit, y, group):
    # Only point-action pairs able to distinguish hypotheses contribute gradients.
    known = (y < 2) & hit.any(1) & ~hit.all(1)
    take = known.any(1)
    names, count = np.unique(group[take], return_counts=True)
    check(len(names) > 0, 'no training comparisons')
    w = known[take]/known[take].sum(1, keepdims=True)
    w /= count[np.searchsorted(names, group[take]), None]*len(names)
    check(np.isclose(w.sum(), 1.), 'training mass')
    return take, w


def objective(theta, design, hit, y, weight):
    q = softmax(design@theta.reshape(4, -1).T, axis=1)
    residual = np.einsum('il,ila->ia', q, hit)-y
    data = (weight*residual**2).sum()
    grad = np.einsum('ia,ila->il', 2*weight*residual, hit)
    logit_grad = q*(grad-(grad*q).sum(1, keepdims=True))
    return data+.0005*(theta@theta), (logit_grad.T@design).ravel()+.001*theta


def fit(x, hit, y, h, kind):
    left, right, _ = pp.counts(hit, y)
    if kind == 'rank':
        return pp.fit(x, h, left, right)
    take, w = weights(hit, y, h)
    check(np.array_equal(take, (left+right).sum(1) > 0), 'objective cohort')
    c, s = x[take].mean(0), x[take].std(0)
    s[s < 1.e-10] = 1.
    design = np.column_stack([np.ones(take.sum()), (x[take]-c)/s])
    opt = minimize(objective, np.zeros(4*design.shape[1]),
                   args=(design, hit[take].astype(float), (y[take] == 0).astype(float), w),
                   method='L-BFGS-B', jac=True, options=dict(maxiter=600, maxcor=32,
                                                           gtol=1.e-8, ftol=1.e-13))
    grad = float(np.abs(opt.jac).max())
    check(opt.success and grad < 1.e-5, str((kind, opt.message, opt.nit, grad)))
    return c, s, opt.x.reshape(4, -1), [int(opt.nit), float(opt.fun), grad]


def predict(inputs, clean):
    table, hit, fields, truth, test, pointers = inputs
    h, k, p = table.T
    check(np.array_equal(table, clean['table']), 'clean alignment')
    fields[0] = clean['clean']
    arrays = dict(table=table[test], hit=hit[test[:len(hit)]], lookup=np.cumsum(test)[pointers]-1)
    fits = {}
    for feature in MODELS:
        x = fields[0][:, 1] if feature == 'offtime' else pp.features(feature, *fields)
        for kind in ('rank', 'set'):
            key = kind+'_'+feature
            fits[key] = []
            scores = np.full((len(table), 4), np.nan)
            for f in range(4):
                rows, sel = np.flatnonzero((k == f) & ~test), (k == f) & test
                y = truth[h[rows], :, p[rows]]
                c, s, coeff, log = fit(x[rows], hit[rows], y, h[rows], kind)
                scores[sel] = np.column_stack([np.ones(sel.sum()), (x[sel]-c)/s])@coeff.T
                fits[key].append(log)
                for tag, arr in zip(('center', 'scale', 'coef'), (c, s, coeff)):
                    arrays[f'{key}_{f}_{tag}'] = arr
            if key in ('rank_echo', 'rank_offtime'):
                ref = 'echo' if key == 'rank_echo' else 'refit'
                check(np.array_equal(scores[pointers], clean[ref+'_scores']), 'clean fit '+key)
            arrays[key+'_scores'] = scores[test]
    return arrays, fits


def laws(z, fits):
    n = len(z['table'])
    yield 'mirror', np.broadcast_to(np.eye(4)[0], (n, 4))
    yield 'uniform', np.full((n, 4), .25)
    for key in fits:
        s = z[key+'_scores']
        yield key+'_hard', np.eye(4)[pp.choose(s)]
        yield key, softmax(s, axis=1)


def oracle_tables():
    # With strictly positive weights and >= 1/2, each row represents one hard rule.
    reps = [np.eye(4, dtype=int)[i]*k+1 for i in range(4) for k in (2, 3)]
    for delta in itertools.product((-1, 0, 1), repeat=3):
        a = sum(delta)
        reps.append([4+a, *(4+2*d-a for d in delta)])
    w = np.array(reps)
    choices = 2*(w@MASKS.T) >= w.sum(1, keepdims=True)
    check(w.min() > 0 and len(np.unique(choices, axis=0)) == 35, 'hard rules')
    return choices


def best_loss(x, y):
    # The minimum on the closed simplex lies in the relative interior of some face.
    best = np.inf
    for face in MASKS[1:]:
        a = x[:, face.astype(bool)]
        b = a[:, -1]
        coeff = np.linalg.lstsq(a[:, :-1]-b[:, None], y-b, rcond=None)[0]
        weights = np.r_[coeff, 1-coeff.sum()]
        if weights.min() >= -1.e-10:
            best = min(best, np.square(a@weights-y).sum())
    return best


def masks(hit):
    return (hit.astype(int)*np.array([1, 2, 4, 8])[None, :, None]).sum(1)


def limits(hit, label):
    known = label < 2
    target = label == 0
    code = masks(hit)
    errors = (hit != target[:, None]) & known[:, None]
    single = errors.sum(2).min(1)
    flexible = errors.all(1).sum(1)
    hard = np.stack([((tab[code] != target) & known).sum(1) for tab in oracle_tables()]).min(0)
    check(((flexible <= hard) & (hard <= single)).all(), 'hard limits')
    best = flexible.astype(float)
    for i in np.where(single > flexible)[0]:
        best[i] = best_loss(hit[i][:, known[i]].T.astype(float), target[i, known[i]].astype(float))
    check(((best >= flexible-1.e-8) & (best <= single+1.e-8)).all(), 'loss limits')
    return dict(single=int(single.sum()), flexible=int(flexible.sum()), hard=int(hard.sum()),
                sites=int((hard < single).sum()), brier=float(best.sum()/known.sum()))


def comparisons(h, hit, y):
    code = masks(hit)
    i, a, b = np.where((y[:, :, None] == 0) & (y[:, None] == 1))
    left, right = code[i, a], code[i, b]
    common = left & right
    kind = np.select([left == right, common == right, common == left], [0, 1, 2], default=3)
    i, a, b = i[kind == 3], a[kind == 3], b[kind == 3]
    # Join opposite labels only when both actions have exactly the same masks across sites.
    keys = {}
    rectangles = []
    for j, u, v in zip(i, a, b):
        key = (h[j], u, v, code[j, u], code[j, v])
        reverse = (h[j], v, u, code[j, v], code[j, u])
        rectangles.extend([j, other, u, v] for other in keys.get(reverse, []))
        keys.setdefault(key, []).append(j)
    return np.bincount(kind, minlength=4), (i, a, b), np.array(rectangles, int).reshape(-1, 4)


def pairing(prob, order, rect):
    i, a, b = order
    d = prob[i, a]-prob[i, b]
    j, q, u, v = rect.T
    x, y = prob[j, u], prob[j, v]
    z, w = prob[q, u], prob[q, v]
    return dict(win=int((d > 0).sum()), tied=int((d == 0).sum()),
                both=int(((x > y) & (w > z)).sum()), reverse=int(((x < y) & (w < z)).sum()),
                rect_tied=int(((x == y) | (w == z)).sum()),
                original=float(((1-x)**2+y*y+z*z+(1-w)**2).sum()),
                swapped=float((x*x+(1-y)**2+(1-z)**2+w*w).sum()))


def score(z, fits, truth, component):
    n = len(z['hit'])
    h, _, p = z['table'][:n].T
    active = np.where(truth[h, 0, p] < 3)[0]
    h, p, hit = h[active], p[active], z['hit'][active]
    label = truth[h, :, p]
    known = label < 2
    variable = known & hit.any(1) & ~hit.all(1)
    check(len(active) == 4065 and known.sum() == 137839, 'active coverage')
    bound = limits(hit, label)
    counts, order, rect = comparisons(h, hit, label)
    model = {}
    for key, weight in laws(z, fits):
        prob = np.einsum('il,ila->ia', weight[active], hit)
        prob[hit.all(1)] = 1.
        err = (prob-(label == 0))**2
        rows = np.column_stack([np.bincount(h, weights=v.sum(1), minlength=39)
                                for v in ((label == 0) & (prob < .5), (label == 1) & (prob >= .5),
                                          known, err*known, variable, err*variable)])
        a, b, c, total, d, sub = rows.sum(0)
        check(a+b >= bound['hard'] and total/c >= bound['brier']-1.e-10, 'oracle')
        model[key] = dict(missed=int(a), spurious=int(b), brier=float(total/c),
                          active_brier=float(sub/d), rows=rows.tolist(), **pairing(prob, order, rect))
    return dict(bounds=bound, models=model, order=counts.tolist(), component=component.tolist(),
                known=int(known.sum()), variable=int(variable.sum()), rectangles=len(rect),
                rect_histories=len(np.unique(h[rect[:, 0]])),
                rect_groups=len(np.unique(component[h[rect[:, 0]]])))


def replay(z, fits, ch, old, ctx, clean):
    read, _ = es.sparse_reader(ch, old, ctx)
    back, events = ch['back'], ch['segments'].any(1).T
    z.update(ids=ch['ids'], pairs=ch['pairs'], base=ch['base'])
    for key, weight in laws(z, fits):
        risk = np.einsum('ij,ij->i', weight[z['lookup'][back]], events)
        drop = risk < .5
        z[key+'_drop'] = drop
        z[key+'_risk'], z[key] = read(drop)
        check((z[key] <= z['base']).all(), 'unexpected alarm')
        if key == 'mirror':
            check(np.array_equal(z[key], z['base']), 'mirror')
        if key == 'rank_echo_hard':
            check(np.array_equal(drop, clean['echo_drop']) and np.array_equal(z[key], clean['echo']),
                  'M59 baseline')


def main(out, data, address, bank, transfer, density, owner, site, challenge, pref, echo):
    torch.set_num_threads(3)
    with (load(out, address, hc.ADDRESS) as old, load(out, bank, hc.sc.gf.BANK) as cache,
          load(out, transfer, hc.ae.ct.PINS['fit']) as ref,
          pp.artifact(out, site, pp.SITE, 'sites.npz') as loc,
          pp.artifact(out, challenge, pp.CHALLENGE, 'predictions.npz') as ch,
          pp.artifact(out, pref, es.PREF, 'predictions.npz') as prev,
          pp.artifact(out, echo, ECHO, 'stable.npz') as clean):
        inputs = es.bank_inputs(data, old, cache, loc, ch, prev)
        z, fits = predict(inputs, clean)
        component = loc['component']
        replay(z, fits, ch, old, hc.ae.ct.sc.sw.context(out, ref, density, old), clean)
    files = {'predictions.npz': save(out, 'predictions.npz', **z)}
    points = score(z, fits, inputs[3], component)
    with load(out, owner, OWNER) as o:
        panel = pp.score_panel(z, o)
    seal(out, files=files, script=digest(Path(__file__)), address=hc.ADDRESS, bank=hc.sc.gf.BANK,
         owner=OWNER, transfer=hc.ae.ct.PINS['fit'], density=hc.ae.ct.al.transfer.PINS['density'],
         site=pp.SITE, challenge=pp.CHALLENGE, pref=es.PREF, echo=ECHO, fits=fits, points=points,
         panel=panel, scope='Development only. History: missing, spurious, known, SSE, variable, '
         'variable SSE. Order: same, superset, subset, incomparable. Rectangles use sum of errors.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
