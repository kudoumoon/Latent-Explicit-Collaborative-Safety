"""L2. Learn two conditional changes from strict nested predictions. No action authority."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, softmax
import torch

from experiments.E4_68H5_update.motion import solve
from experiments.E4_68K_relations import complement as c
from experiments.E4_68K_relations.dispute import disputed
from experiments.E4_68K_relations.packet import DISPUTE, loaded
from experiments.E4_68K_relations.readout import basis, fixed_basis, receipts
from experiments.E4_68K_relations.joint import law, marginal, association
from .nested import compact, PAIRS, training, e, f, setup, LINK, REPLIES

SEEDS = f.SEEDS
FORMS = ('rate', 'scores', 'reply', 'address', 'rotated')
ARMS = ('pooled', *FORMS, *('pair_'+name for name in FORMS[1:]))
PARENT = np.broadcast_to(np.arange(39)[:, None]//3, (39, 34))


def signals(public, book):
    """The isolated mask is a restrictive counterfactual test, not a passage certificate."""
    _, kept = receipts(public, book, True)
    drop = book['drop'].any(-1)
    alive = kept.any(-1) | book['surviving'] | book['hit']
    flow = book['moving'] | book['center_flow']
    reduce = lambda a: a.any((-1, -2))
    bits = dict(drop=reduce(drop), isolated=reduce(drop) & ~reduce(alive | flow),
                hit=reduce(book['hit']), unknown=reduce(book['unknown']))
    # Four flags per tile per interval. A missing old sample is never a clearance.
    trace = np.stack((alive, flow, drop, book['unknown']), -1).astype(float)
    return bits, trace


def bind(rows, response, shift=0):
    """Condition on relative rank among the four paid tiles, not among all 7800 sources."""
    q = softmax(rows['site'], axis=-1)
    values = np.stack((q, np.tanh(rows['vote']), np.log1p(rows['pair'])), -1)
    # Offset applies before interaction, preserving the entire hand of responses.
    v = np.roll(values, shift, axis=2)
    linked = np.einsum('hatk,hatsr->hasrk', v, response)
    count = response.sum(2)
    return (linked / np.maximum(count[..., None], 1.)).reshape(*q.shape[:2], -1)


def expert(public, book, raw, inputs, tr, labels):
    """Reconstruct I8 and K2 by fitting on tr only. Other rows are read without labels."""
    fixed = fixed_basis(public)
    yf, ya = labels
    mask = yf | ya
    df, _ = marginal(fixed[tr], yf, False)
    pf = expit(fixed @ df)
    center, measured = raw['center'], raw['measured']
    motion_x = np.concatenate((center, measured), -1)
    motion, _ = solve(motion_x[tr], raw['offset'][tr], mask)
    delta = motion_x @ motion
    prior = logit(inputs['risk']) + delta
    views = [basis(fixed, center, measured if paid else np.zeros_like(measured),
                   receipts(public, book, paid)[0], inputs['pooled']) for paid in (False, True)]
    x, ctx = (np.concatenate([v[j][tr] for v in views]) for j in (0, 1))
    u, v = (np.tile(a, (2, 1)) for a in labels)
    beta, _ = marginal(x, v, True)
    rho, _ = association(ctx, np.tile(pf[tr], (2, 1)), expit(x @ beta), u, v)
    pre, post = [law(pf, expit(obs @ beta), ref @ rho) for obs, ref in views]
    partner = 1.-post[..., 0]
    info = np.stack((prior, logit(partner), delta, pf, post[..., 2], post[..., 3],
                     pre[..., 0]-post[..., 0], post[..., 2]-pre[..., 2]), -1)
    return info, dict(fixed=df.tolist(), motion=motion.tolist(), active=beta.tolist(),
                      association=rho.tolist())


def design(info, local, trace):
    ones = np.ones_like(info[..., :1])
    scores = np.concatenate((ones, info[..., :2]), -1)
    reply = np.concatenate((ones, info, trace.max(2).reshape(39, 34, -1)), -1)
    return dict(rate=ones, scores=scores, reply=reply,
                address=np.concatenate((reply, bind(local, trace)), -1),
                rotated=np.concatenate((reply, bind(local, trace, 1)), -1))


def contrast(x, y, parent):
    """One unit of total weight per mixed parent, scaled to the point loss mass."""
    pairs = []
    for p in np.unique(parent):
        a, b = x[(parent == p) & y], x[(parent == p) & ~y]
        if len(a) and len(b):
            pairs.append((a[:, None]-b).reshape(-1, x.shape[-1]))
    return pairs


def logistic(x, y, pairs):
    from scipy.optimize import minimize
    history = []

    def obj(w):
        z = x @ w
        val = (np.logaddexp(0., z)-y*z).sum() + .5*(w @ w)
        grad = x.T @ (expit(z)-y) + w
        for mat in pairs:
            scale = len(x)/(len(pairs)*len(mat))
            t = mat @ w
            val += scale*np.logaddexp(0., -t).sum()
            grad -= scale*(mat.T @ expit(-t))
        history.append(float(val))
        return val, grad

    result = minimize(obj, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B',
                      options={'ftol':1.e-12, 'maxiter':400})
    e.check(result.success and np.isfinite(history).all(), str(result.message))
    return result.x, history


def teachers(x, y, base, guard, train, test):
    """Return both heads for every test row. No thresholding by the individual seed yet."""
    prior, partner = (expit(x['scores'][..., j]) for j in (1, 2))
    scope = disputed(prior, partner, guard & (base >= .5))
    scope[test] = False
    e.check(not np.intersect1d(train//3, test//3).size and not scope[test].any(), 'fold leak')
    stats, outputs = {}, {arm: [] for arm in ARMS}
    for name, keep in [('add', prior < .5), ('remove', prior >= .5)]:
        use = scope & keep
        mixed = contrast(x['scores'][use], y[use], PARENT[use])
        ok = np.unique(y[use]).size == 2
        meta = dict(identifiable=ok, rows=int(use.sum()), dangerous=int(y[use].sum()),
                    parents=np.unique(PARENT[use]).tolist(), mixed=len(mixed),
                    pairs=sum(map(len, mixed)), fits={})
        stats[name] = meta
        for arm in ARMS:
            key = 'scores' if arm == 'pooled' else arm.removeprefix('pair_')
            choose = scope if arm == 'pooled' else use
            if not ok:
                # Abstain for the entire direction across seeds at assembly.
                outputs[arm].append(np.full((len(test), 34), np.nan))
                continue
            features = x[key][choose]
            pairs = contrast(features, y[choose], PARENT[choose]) if arm.startswith('pair_') else []
            beta, trace = logistic(features, y[choose], pairs)
            meta['fits'][arm] = dict(coef=beta.tolist(), trace=trace)
            outputs[arm].append(expit(x[key][test] @ beta))
    return {k: np.stack(v) for k,v in outputs.items()}, stats


def route(both, ref, test):
    # When no direction can be learned, leave the baseline untouched and count it.
    usable = np.isfinite(both).all(0)
    rows = np.where(ref[:3, test] >= .5, both[:, 1], both[:, 0])
    rows = np.where(np.isfinite(rows), rows, ref[:3, test])
    stack = np.where(usable, np.where(np.isfinite(both), both, 0.).mean(0), ref[3, test])
    avg = np.where(ref[3, test] >= .5, stack[1], stack[0])
    e.check(np.isfinite(rows).all() and np.isfinite(avg).all(), 'unroutable')
    return rows, avg


def main(out, prep, target, owners, h5, field, fit, dispute, nested):
    device = setup()
    e.check(e.digest(dispute/'done.json') == DISPUTE and e.digest(field/'done.json') == c.FIELD
            and e.digest(fit/'done.json') == c.FIT, 'K inputs')
    e.check(e.digest(nested/'done.json') == '3d1a40928a079d4814fb99fc8b923d1810fcd486716ca04c01759574e73baa4b', 'training bank seal')
    s = json.loads((nested/'done.json').read_bytes())
    e.check(s['link'] == LINK and s['replies'] == REPLIES and s['field'] == c.FIELD and
            s['target'] == e.TARGET and s['seeds'] == list(SEEDS), 'inner input version')
    d = json.loads((dispute/'done.json').read_bytes())
    frozen = loaded(dispute/'snapshot.npz', d, 'snapshot')
    ref = frozen['I8_risk']
    action, guard = e.geometry(prep/'public.npz')
    pub, book, raw, info = c.load_inputs(field, target, owners, h5)
    e.check(e.digest(prep/'public.npz') == e.PUBLIC and np.array_equal(action, pub['action']),
            'candidate ledger')
    with np.load(h5/'features.npz') as data:
        raw['offset'] = data['offset']
    flags, response = signals(pub, book)
    result = dict(flags)
    for arm in ARMS:
        result[arm] = np.full((3, 39, 34), np.nan)
        result[arm+'_mean'] = np.full((39, 34), np.nan)
    log, drift, replay = {}, [], {}
    valid = torch.as_tensor(pub['valid'], device=device)
    ids = torch.as_tensor(pub['ids'], device=device)

    def bank(local, tr):
        with np.load(owners/'owners.npz') as data:
            labels = [data[key][tr, :, 1] < -.001 for key in ('fixed', 'active')]
        a, params = expert(pub, book, raw, local, tr, labels)
        return design(a, local, response), params

    # An inner fit is shared between two outer tasks that exclude the same fold pair.
    inner = {}
    for j, split in enumerate(PAIRS):
        train = training(split)
        e.check(s['splits'][j] == dict(exclude=list(split), train=train.tolist()), 'inner cohort')
        for seed in SEEDS:
            local = c.read(nested, f'inner_{j}_{seed}', s)
            x, params = bank(local, train)
            inner[split, seed] = x, local['risk']
            replay[f'{j}_{seed}'] = params
    teaching = {}
    for outer in range(4):
        train, test = f.fold_ids(outer)
        with np.load(target) as t:
            y = np.zeros((39, 34), bool)
            y[train] = t['y'][train]
        heads = {arm: [] for arm in ARMS}
        edges = {k:torch.as_tensor(v, device=device) for k,v in
                 c.read(field, f'edges_{outer}', info).items() if k in ('lift','mass')}
        for i, seed in enumerate(SEEDS):
            data = {k:torch.as_tensor(v, device=device) for k,v in
                    c.read(field, f'field_{outer}_{seed}', info).items()}
            local = compact({**data, **edges}, valid, ids)
            x, params = bank(local, train)
            score = expit(x['scores'][test, :, 1:])
            err = [float(np.abs(score[..., j]-frozen[key][i, test]).max())
                   for j, key in enumerate(('I8_risk','partner'))]
            e.check(max(err) < 1.e-9, 'frozen expert replay')
            drift.append(err)
            base = local['risk'].copy()
            count = np.zeros(39, int)
            for split in PAIRS:
                if outer not in split:
                    continue
                held = next(h for h in split if h != outer)
                tx = f.fold_ids(held)[1]
                xt, g = inner[split, seed]
                for k in x:
                    x[k][tx] = xt[k][tx]
                base[tx] = g[tx]
                count[tx] += 1
            e.check((count[train] == 1).all() and not count[test].any(), 'inner coverage')
            e.check(all(np.isfinite(v).all() for v in x.values()), 'incomplete features')
            pred, stats = teachers(x, y, base, guard, train, test)
            key = f'{outer}_{seed}'
            log[key] = dict(train=train.tolist(), test=test.tolist(), teaching=stats, params=params)
            teaching[key+'_x'] = x['address']
            teaching[key+'_rot'] = x['rotated']
            teaching[key+'_base'] = base
            for arm in ARMS:
                heads[arm].append(pred[arm])
            print(key, err, [(k,v['rows'],v['dangerous'],v['mixed']) for k,v in stats.items()], flush=True)
        for arm, h in heads.items():
            both = np.stack(h)
            rows, mean = route(both, ref, test)
            result[arm][:, test], result[arm+'_mean'][test] = rows, mean
    e.check(all(np.isfinite(v).all() for v in result.values()), 'incomplete')
    pred = e.save(out, 'pred.npz', **result)
    matrix = e.save(out, 'teaching.npz', **teaching)
    with (out/'fits.json').open('x') as stream:
        json.dump(dict(fold=log, nested=replay), stream, allow_nan=False)
    counts = {k:{a:{b:c for b,c in v.items() if b!='fits'} for a,v in r['teaching'].items()}
              for k,r in log.items()}
    e.seal(out, pred=pred, matrix=matrix, fits=e.digest(out/'fits.json'), arms=ARMS,
           nested=e.digest(nested/'done.json'), dispute=DISPUTE, field=c.FIELD, fit=c.FIT,
           target=e.TARGET, seeds=SEEDS, maximum_drift=np.max(drift, axis=0).tolist(),
           counts=counts, peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
