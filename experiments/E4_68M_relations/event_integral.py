"""M63. OUT DATA BANK OWNER CHALLENGE SURVIVE ADDRESS. Development histories only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import event_survival as ev, relative_events
from .leverage import check, digest, load, seal, OWNER
from .signature_targets import save

hc, pp = ev.hc, ev.pp
SURVIVE = '77279292cfd242779241844d2f779317781f74c4a90236bb13a35ebd3ecfa734'


def pool(weight, features):
    """Rows are physical sampling sites, columns are paths and actions."""
    mass = weight.sum(0)
    moment = weight.reshape(len(weight), -1).T @ features
    moment = moment.reshape(*mass.shape, -1)/(1.+mass[..., None])
    block = np.concatenate([np.log1p(mass)[..., None], moment], -1)
    return block.swapaxes(0, 1).reshape(mass.shape[1], -1)


def summarize(x, obs, i, arm, loc, prior, pairs, hit):
    offset = x[arm+'_offset'][:, loc].astype(float)
    path = hc.history(obs.point[i, loc], offset)
    margin = -.001-ev.mg.clearance(path, obs.action[i])
    w = expit(margin/.02)*prior[:, None, None]
    motion = np.column_stack([np.linalg.norm(offset, axis=-1).T,
                              x[arm+'_concentration'][:, loc].T])
    if arm == 'geometry':
        return dict(geometry=pool(w, motion))
    def look(name):
        return x[name+'_appearance'][:, loc].transpose(1, 0, 2).reshape(len(loc), 6)
    app = look(arm)
    if arm == 'shifted':
        return dict(shifted=pool(w, np.column_stack([motion, app])))
    pos = np.searchsorted(loc, pairs[:, 2])
    check(np.array_equal(loc[pos], pairs[:, 2]) and
          np.array_equal(margin[pos, :, pairs[:, 1]] > 0., hit), 'path sign')
    result = dict(motion=pool(w, motion), mass=np.log1p(w.sum(0)).T)
    for key, val in dict(full=app, wrong=look('shifted'),
                         global_mean=np.broadcast_to(app.mean(0), app.shape),
                         roll=np.roll(app, len(loc)//2, axis=0)).items():
        result[key] = pool(w, np.column_stack([motion, val]))
    return result


def features(data, cache, ch, keep):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    obs = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    index, valid = cache['index'], cache['valid']
    take = np.flatnonzero(index[:, 1] == cache['fold'][index[:, 0]])
    check(np.array_equal(index[take, 0], np.arange(len(ids))) and
          np.array_equal(ids, cache['ids']), 'inference order')
    fields = {k: cache[k][take[keep]] for k in cache.files
              if k.endswith(('_appearance', '_offset', '_concentration', 'source'))}
    pairs, hit = ch['pairs'], ch['segments'].any(1).T
    design = {}
    for n, i in enumerate(np.flatnonzero(keep)):
        loc = np.flatnonzero(valid[i])
        row = {k: v[n] for k, v in fields.items()}
        prior = row['source'].astype(float).mean(0)[loc]
        use = pairs[:, 0] == i
        for arm in ('geometry', 'hy', 'shifted'):
            block = summarize(row, obs, i, arm, loc, prior, pairs[use], hit[use])
            for k, value in block.items():
                design.setdefault(k, []).append(value)
        if n % 10 == 0:
            print('history', n+1, flush=True)
    return {k: np.stack(v) for k, v in design.items()}, x['action'][keep], valid[keep].sum(1)


def fit(x, labels):
    x, y = x.reshape(-1, x.shape[-1]), labels.ravel().astype(float)
    mean, scale = x.mean(0), x.std(0)
    good = scale > 1.e-10
    z = np.column_stack([np.ones(len(y)), (x[:, good]-mean[good])/scale[good]])
    def objective(coef):
        logit = z@coef
        reg = .001*coef
        reg[0] = 0.
        loss = np.mean(np.logaddexp(0., logit)-y*logit)
        return loss+.5*coef@reg, z.T@(expit(logit)-y)/len(y)+reg
    opt = minimize(objective, np.zeros(z.shape[1]), method='L-BFGS-B', jac=True,
                   options=dict(maxiter=600, maxcor=40, gtol=1.e-8, ftol=1.e-13))
    grad = float(np.abs(opt.jac).max())
    check(opt.success and grad < 1.e-5, str((opt.message, opt.nit, grad)))
    slope = np.zeros_like(mean)
    slope[good] = opt.x[1:]/scale[good]
    return np.r_[opt.x[0]-mean@slope, slope], [int(opt.nit), grad]


def train(design, y, fold, component):
    scores = {name: np.full(y.shape, np.nan) for name in ['constant', *design]}
    weights, diagnostics = {}, {}
    for f in range(4):
        test = fold == f
        check(not np.intersect1d(component[test], component[~test]).size, 'asset leakage')
        rate = y[~test].mean()
        scores['constant'][test] = np.log(rate/(1.-rate))
        for key, x in design.items():
            if key == 'roll':
                continue
            coef, stats = fit(x[~test], y[~test])
            weights.setdefault(key, []).append(coef)
            diagnostics.setdefault(key, []).append(stats)
            for target in ([key, 'roll'] if key == 'full' else [key]):
                scores[target][test] = coef[0]+design[target][test]@coef[1:]
    check(all(np.isfinite(s).all() for s in scores.values()), 'incomplete folds')
    return scores, {'coef_'+k: np.stack(v) for k, v in weights.items()}, diagnostics


def budget(logit, pool_mask, ids, fold, active):
    chosen = np.zeros_like(pool_mask)
    lo, hi = 0, 0
    for f in range(4):
        h, a = np.nonzero(pool_mask & (fold[:, None] == f))
        n = len(h)//20
        check(n > 0, 'empty budget')
        s = logit[h, a]
        order = np.lexsort((a, ids[h], -s))
        chosen[h[order[:n]], a[order[:n]]] = True
        cut = s[order[n-1]]
        top, tie = s > cut, s == cut
        need = n-top.sum()
        label = active[h, a]
        fixed = label[top].sum()
        lo += fixed+max(0, need-(~label[tie]).sum())
        hi += fixed+min(need, label[tie].sum())
    return chosen, [int(lo), int(hi)]

def evaluate(z, scores, action):
    active, fixed = z['active_block'], z['fixed_block']
    danger, contact = z['y'], z['contact']
    cats = [active & ~fixed, fixed & ~active, fixed & active, ~danger & ~contact, contact]
    check(np.all(np.sum(cats, 0) == 1), 'partition')
    def count(mask):
        return [int((mask & c).sum()) for c in cats]
    h, j, a, clean = relative_events.pairs(z['group'], z['component'], z['fold'],
                                          z['linked'], action, dict(danger=danger, fixed=fixed))
    h, j, a = h[clean], j[clean], a[clean]
    length = np.round(np.linalg.norm(action, axis=-1), 5)
    i, b, c = np.where((active & ~fixed)[:, :, None] & ~danger[:, None, :] &
                       (length[:, :, None] == length[:, None, :]))
    use = (b >= 2) & (c >= 2)
    i, b, c = i[use], b[use], c[use]
    def rank(delta):
        return [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]
    quiet = ~z['base'] & ~z['pre']
    report = {}
    for k, s in scores.items():
        pos = s >= 0.
        reserve, edge = budget(s, quiet, z['ids'], z['fold'], active)
        loss = (expit(s)-active)**2
        def grouped(key):
            return [[int(t), int((z[key] == t).sum()), float(loss[z[key] == t].mean())]
                    for t in np.unique(z[key])]
        report[k] = dict(brier=float(loss.mean()), nll=float(np.mean(np.logaddexp(0., s)-active*s)),
                         folds=grouped('fold'), components=grouped('component'),
                         history=rank(s[h, a]-s[j, a]), action=rank(s[i, b]-s[i, c]),
                         alarms=count(pos), extra=count(pos & quiet),
                         original=count((pos & quiet)[:, :1] & (np.arange(34) == 0)),
                         quota=count(reserve), tie_range=edge)
        z['quota_'+k] = reserve
    examples = [dict(key=[int(z['ids'][r]), int(t)], eligible=bool(quiet[r, t]),
                     fixed=bool(fixed[r, t]),
                     prob={k: float(expit(s[r, t])) for k, s in scores.items()},
                     selected=[k for k in scores if z['quota_'+k][r, t]])
                for r, t in zip(*np.nonzero(~z['base'] & active))]
    return dict(panel=report, examples=examples, population=count(np.ones_like(active)),
                quiet=count(quiet), baseline=count(z['base']), changed=int(
                    (np.abs(scores['full']-scores['roll']) > 1.e-10).sum()),
                valid=int(z['coverage'].sum()), events=len(np.unique(z['group'])))


def main(out, data, bank, owner, challenge, survive, address):
    with (load(out, bank, hc.sc.gf.BANK) as cache, load(out, owner, OWNER) as o,
          load(out, address, hc.ADDRESS) as old,
          pp.artifact(out, challenge, pp.CHALLENGE, 'predictions.npz') as ch,
          pp.artifact(out, survive, SURVIVE, 'predictions.npz') as m62):
        check(all(np.array_equal(o['ids'], parent['ids']) for parent in [cache, old, ch, m62])
              and np.array_equal(cache['fold'], o['fold']), 'alignment')
        keep = ~o['linked']
        z = {k: o[k][keep] for k in ('ids', 'active_block', 'fixed_block', 'y', 'contact',
                                     'component', 'fold', 'linked')}
        check(keep.sum() == 89 and len(np.unique(z['component'])) == 21 and
              z['active_block'].sum() == 111, 'scope')
        z.update(base=m62['full_action'][keep], pre=old['pre'][keep])
        design, action, z['coverage'] = features(data, cache, ch, keep)
    scores, weights, diagnostics = train(design, z['active_block'], z['fold'], z['component'])
    check(digest(data/'private.json') == json.loads((data/'done.json').read_bytes())['private'],
          'event key hash')
    rows = json.loads((data/'private.json').read_bytes())['rows']
    z['group'] = np.unique([str(rows[i]['event']) for i in z['ids']], return_inverse=True)[1]
    report = evaluate(z, scores, action)
    sha = save(out, 'predictions.npz', **z, **weights, **scores,
               **{'design_'+k: v for k, v in design.items()})
    seal(out, files={'predictions.npz': sha}, script=digest(Path(__file__)), bank=hc.sc.gf.BANK,
         owner=OWNER, challenge=pp.CHALLENGE, survive=SURVIVE, address=hc.ADDRESS,
         inputs=digest(data/'done.json'), diagnostics=diagnostics, **report,
         scope='Development. Counts active only, fixed only, both, free, contact. '
         'Ranks win, tie, loss. No physical query or executed decisions.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
