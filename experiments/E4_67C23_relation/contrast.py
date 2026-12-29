"""C23-F. Address-specific difference of action differences. Fixed development panel."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require
from . import relation as r
from .relation import s, b, e, a, ev, dump, digest

ll = s.ll
SOURCE = '046807d5b7b7c45b832c3e8874ab87f0d186a4bac1aaeeb86ce91e2cba37c0f5'
SHIFTS = dict(true=0, opposite=6, next=1)


def shift(mask, offset):
    return np.roll(mask.reshape(-1, 12, 12), offset, 2).reshape(mask.shape)


def training_rows(y, act):
    ii, jj, mass = ll.pairs(y, act)
    ix = np.flatnonzero(y.ravel() >= 0)
    rows = np.column_stack([ix[ii], ix[jj]])
    require((y.ravel()[rows] == [1, 0]).all() and (rows[:, 0]//34 == rows[:, 1]//34).all(),
            'pair remap')
    return rows, mass


def feature(motion, phi, h):
    return np.concatenate(r.blocks(motion, phi, h, 'H'), -1)


def contrasts(rows, proof, motion, phi, h, alt, mul):
    """No targets in prediction. This operator is for auxiliary training or post-hoc tests."""
    def take(x):
        return x[rows//34, rows % 34]

    z, f, p, m = map(take, (h, alt, phi, motion))
    base = feature(m, p, z)
    true = proof.reshape(-1, 144)[rows[:, 0]]
    masks = {k: shift(true, v) for k, v in SHIFTS.items()}
    stats, trace = {}, dict(mask=true, rows=rows)
    for k, mask in masks.items():
        changed = np.where(mask[:, None, :, None], f, z)
        delta = (base-feature(m, p, changed))*mul
        trace[k] = delta
        stats[k] = dict(positions=int(mask.sum()), overlap=int((mask & true).sum()),
                        proof_donors=int((shift(mask, -1) & true).sum()),
                        zero=int(((delta[:, 0] == delta[:, 1]).all(1) & true.any(1)).sum()))
    return stats, trace


def extra(w, diff, mass, denom):
    margin = diff @ w[1:]
    return mass @ np.logaddexp(0., -margin)/denom, np.r_[0., -(mass*expit(-margin)) @ diff/denom]


def fit(x, y, groups, actions, trace, mass, key):
    size = y.size//3
    ok = y >= 0
    terms = ll.conditional._strata(y, groups)[0]
    pairs = ll.pairs(y, actions)
    d = trace[key][:, 0]-trace[key][:, 1]
    use = trace['mask'].any(1)
    def obj(w):
        loss, grad = ll.objective(x[ok], y[ok].astype(float), terms, size, pairs, w)
        cost, vec = extra(w, d[use], mass[use], size)
        return loss+cost, grad+vec
    sol = minimize(obj, np.zeros(x.shape[-1]+1), jac=True, method='L-BFGS-B', options=ll.OPTIONS)
    residual = float(abs(sol.jac).max())
    require(sol.success and residual < ll.GRAD_LIMIT['absolute'] and np.isfinite(sol.x).all(),
            'fit '+str(sol.message))
    return sol.x, dict(loss=float(sol.fun), residual=residual, steps=int(sol.nit))


def restore_phi(field, records, reference):
    # Preserve C23-A's stack layout and its einsum reduction order.
    parts = []
    for key in b.KEYS:
        row = s.read(field, key, records[key], e.FIELDS)
        parts.append(e.geometry(row, row['actions'])[0])
    phi = np.stack(parts)
    require(np.array_equal(phi, reference), 'physical inputs differ')
    return phi


def history(prior, field, bank, tr, old):
    meta = s.check(prior, s.A1)
    records = s.check(field, b.tokens.FIELD)['records']
    ids = np.concatenate([tr['ids'], old['ids']])
    keys = s.check(bank, b.TOKENS)['records']
    rays = e.role.column(bank, keys, ids, 'address')[..., b.RAY_COLS]
    hidden = e.role.column(bank, keys, ids, 'H')
    acts = np.stack([s.read(field, k, records[k], ('actions',))['actions'] for k in b.KEYS])
    phi, context, info = e.panel(field, ids, acts, rays)
    oof = s.read(prior, 'training', meta['training'], ('oof__H',))['oof__H']
    scores = []
    for j in (*e.FOLDS, -1):
        cols = tuple('fold'+str(j)+'__'+k for k in ('mu', 'scale', 'coef', 'centre'))
        values = s.read(prior, 'H', meta['weights']['H'], cols)
        model = {k.split('__')[1]: v for k, v in values.items()}
        rows = np.flatnonzero(tr['fold'] == j) if j >= 0 else np.arange(b.N, len(ids))
        v = hidden[rows]
        native = e.response(context[rows], v, model)
        perm = np.roll(np.arange(144).reshape(12, 12), 1, 1).ravel()
        moved = e.response(context[rows], v[:, perm], model)
        if j >= 0:
            require(np.array_equal(oof[rows], native), 'OOF projection replay')
            scores.append((rows, moved))
        else:
            require(np.array_equal(old['scores__H'], a.project(phi[rows], native))
                    and np.array_equal(old['scores__roll'], a.project(phi[rows], moved)),
                    'dev projection replay')
    moved = np.empty_like(oof)
    for rows, delta in scores:
        moved[rows] = delta
    phi = restore_phi(field, records, phi)
    return phi, a.project(phi[:b.N], oof), a.project(phi[:b.N], moved)


def blind(out, source, prior, field, bank, margin):
    pin = s.check(source, SOURCE)
    require(pin['script'] == digest(r.__file__), 'baseline source')
    tr, cls, groups, actions, old, _, _ = s.inputs(prior, field, margin)
    baseline = s.read(source, 'H', pin['weights']['H'], ('scales', 'weight'))
    y = np.minimum(cls, 1)
    proof = tr['events'][..., 0].swapaxes(1, 2)
    phi, h, alt = history(prior, field, bank, tr, old)
    motion = s.movement(actions)
    mu, mul = baseline['scales']
    design = feature(motion, phi[:b.N], h)
    train = s.read(source, 'training', pin['training'], ('x__H', 'fold', 'y'))
    require(np.array_equal(design, train['x__H']) and np.array_equal(tr['fold'], train['fold'])
            and np.array_equal(train['y'], y), 'fixed design replay')
    rows, mass = training_rows(y, actions)
    stats, trace = contrasts(rows, proof, motion, phi[:b.N], h, alt, mul)
    ids = trace['mask'].any(1)
    report = dict(all=len(rows), used=int(ids.sum()), actions=len(np.unique(rows[ids, 0])),
                  size=y.size//3, mask=stats, fits={})
    models = dict(base=baseline['weight'])
    for key in SHIFTS:
        models[key], report['fits'][key] = fit((design-mu)*mul, y, groups, actions, trace, mass, key)
    mv, p = s.movement(old['actions']), phi[b.N:]
    x = dict(actions=old['actions'], ids=old['ids'], idx__direct=old['idx__direct'],
             idx__A=old['idx__H'], risk__A=old['risk__H'])
    hero = s.read(source, 'predictions', pin['predictions'], ('risk__H', 'risk__roll', 'idx__H'))
    for key, weight in models.items():
        for name, code in [('H', ''), ('roll', '_roll')]:
            v = old['scores__'+name]
            k = 'H' if key == 'true' else key
            params = dict(scales=baseline['scales'], weight=weight)
            value = r.e.readout(r.blocks(mv, p, v, 'H'), params)
            rev = r.e.readout(r.blocks(mv[:, ::-1], p[:, ::-1], v[:, ::-1], 'H'), params)
            require(np.array_equal(value, rev[:, ::-1]), 'reversal')
            x['risk__'+k+code] = value
            # Old and new weights receive identical addresses, including under the global stress.
            x['idx__'+k+code] = hero['idx__H']
    require(np.array_equal(x['risk__base'], hero['risk__H'])
            and np.array_equal(x['risk__base_roll'], hero['risk__roll'])
            and np.array_equal(r.pick(old['scores__H'], p), hero['idx__H']), 'A header')
    receipt = dict(weights=b.save(out, 'weights', dict(**models, scales=baseline['scales'])),
                   training=b.save(out, 'training', dict(**trace, mass=mass)),
                   predictions=b.save(out, 'predictions', x))
    return receipt, report, x.keys(), (mv, p, old['scores__H'], old['scores__roll'], mul), models

def effect(raw, x, state, models):
    rows = raw['row__within']
    danger = rows[:, 0]
    proof = raw['proof']
    nominated = np.zeros_like(proof)
    np.put_along_axis(nominated, x['idx__A'], True, 2)
    report, save = {}, {}
    for label, p in [('all', proof), ('A', proof & nominated)]:
        stats, trace = contrasts(rows, p, *state)
        save.update({label+'__'+k: v for k, v in trace.items()})
        ok = trace['mask'].any(1)
        ids = danger[ok]
        _, ix, count = np.unique(ids, return_inverse=True, return_counts=True)
        scene = raw['scene'][ids//34]
        def equal(x):
            return np.bincount(ix.ravel(), weights=x)/count
        card = dict(n=len(ids), actions=len(count), mask=stats)
        for k, w in models.items():
            logits = x['risk__'+('H' if k == 'true' else k)].ravel()[rows][ok]
            orig = logits[:, 0]-logits[:, 1]
            deltas, data = {}, {}
            for name in SHIFTS:
                delta = ll.accumulate(trace[name][ok], w[1:], 0.)
                dm = delta[:, 0]-delta[:, 1]
                changed = orig-dm
                deltas[name] = dm
                data[name] = dict(mean=float(dm.mean()), action=float(equal(dm).mean()),
                                  d=float(delta[:, 0].mean()), f=float(delta[:, 1].mean()),
                                  helps=int((dm > r.TOL).sum()), hurts=int((dm < -r.TOL).sum()),
                                  restores=int(((orig > r.TOL) & (changed <= r.TOL)).sum()),
                                  breaks=int(((orig <= r.TOL) & (changed > r.TOL)).sum()))
            difference = deltas['true']-deltas['opposite']
            leave = [float((difference[scene != j]/count[ix.ravel()[scene != j]]).sum()/
                           len(np.unique(ids[scene != j]))) for j in np.unique(scene)]
            data.update(matched_gap=float(equal(difference).mean()), omit_range=[min(leave), max(leave)],
                        better=int((equal(difference) > r.TOL).sum()),
                        worse=int((equal(difference) < -r.TOL).sum()))
            card[k] = data
        report[label] = card
    return report, save


def main(out, source, prior, field, bank, margin, score):
    pins, fits, keys, state, models = blind(out, source, prior, field, bank, margin)
    print('sealed before scoring', pins, flush=True)
    x = b._npz(out/'predictions.npz', pins['predictions'], keys)
    # Crosses require the frozen geometry nominations. Preserve the F2 outputs byte for byte.
    require(pins == dict(weights='9a87d7f77531d9e241607b5188ce3ef90f006757a5fbbc8378bcebd794fbde5e',
                         training='950eb123fb1da6a627b818e79e0c06bd34703b51af21b74ebbcd678186b23baa',
                         predictions='82afeb70f1fa93eccadb7efbe0b3289f0f095663d5faacf5f6bfa9c92c5d3806'),
            'F2 locked estimates')
    ref = s.read(source, 'predictions', s.check(source, SOURCE)['predictions'],
                 ('actions', 'ids', 'idx__geo', 'risk__geo'))
    require(all(np.array_equal(ref[k], x[k]) for k in ('actions', 'ids')), 'control order')
    x.update(ref)
    report, raw = ev.evaluate(score, x)
    report['fixed'] = r.cross(raw, x)
    report['contrast'], trace = effect(raw, x, state, models)
    require(report['fixed']['within']['base']['fixed'] == 193
            and report['joint']['within']['base']['joint'] == 198
            and report['contrast']['A']['base']['true']['restores'] == 6
            and report['contrast']['A']['base']['true']['breaks'] == 4, 'A counterfactual')
    dump(out/'done.json', dict(parent=SOURCE, parents=s.PARENTS, bank=b.TOKENS, script=digest(__file__),
                               traces=b.save(out, 'traces', trace), private=b.save(out, 'private', raw),
                               **pins, summary=dump(out/'summary.json', dict(training=fits, **report))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
