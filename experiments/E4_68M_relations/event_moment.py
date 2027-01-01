"""M64. OUT DATA BANK M63. Compare history-level and spatial interaction terms."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import event_integral as ig
from .leverage import check, digest, load, seal
from .signature_targets import save

PIN = 'ac8224564f0dc83688d0308db28cfc4da8675dfa846481274cf5d1a2ef270188'
hc = ig.hc


def coupled(p, s):
    """Integral of s(t+.5 mod 1) over each atom of a weighted empirical CDF."""
    check((p >= 0).all() and abs(p.sum()-1.) < 1.e-10, 'mass')
    edges = np.r_[0., p.cumsum()]
    edges /= edges[-1]
    area = np.vstack([np.zeros(s.shape[1]), (np.diff(edges)[:, None]*s).cumsum(0)])
    t = edges+.5
    u = t % 1.
    j = np.searchsorted(edges, u, side='right')-1
    partial = area[j]+(u-edges[j])[:, None]*s[j]+np.floor(t)[:, None]*area[-1]
    result = np.diff(partial, axis=0)
    check(np.max(np.abs(result.sum(0)-area[-1])) < 1.e-10, 'rotated marginal')
    return result


def moments(weight, speed, app):
    n, paths, actions = weight.shape
    rows = []
    for k in range(paths):
        values = []
        for a in range(actions):
            w = weight[:, k, a]
            mass = w.sum()
            if mass == 0.:
                values.append(np.zeros(2+4*app.shape[1]))
                continue
            p = w/mass
            u = speed[:, a]
            eu, es = p@u, p@app
            same = (p*(u-eu))@app
            different = (u-eu)@coupled(p, app)
            values.append((mass/(1.+mass))*np.r_[eu, p@(u*u), p@(app*app), eu*es,
                                                  same, different])
        rows.append(values)
    return np.array(rows).transpose(1, 0, 2)


def inputs(data, cache, old):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    loc = np.flatnonzero(np.isin(ids, old['ids']))
    check(np.array_equal(ids, cache['ids']) and np.array_equal(ids[loc], old['ids'])
          and np.array_equal(cache['fold'][loc], old['fold']), 'ids and folds')
    x = {k: v[ids[loc]] for k, v in public.items()}
    obs = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    index = cache['index']
    take = np.flatnonzero(index[:, 1] == cache['fold'][index[:, 0]])[loc]
    check(np.array_equal(index[take, 0], loc), 'bank selection')
    ok, prior = cache['valid'][loc], cache['source'][take].astype(float).mean(1)
    offsets = cache['hy_offset'][take].astype(float)
    appearance = cache['hy_appearance'][take]
    rows, ctx, mass, local = [], [], [], []
    for i, valid in enumerate(ok):
        delta = offsets[i][:, valid]
        app = appearance[i][:, valid].transpose(1, 0, 2).reshape(valid.sum(), 6)
        paths = hc.history(obs.point[i, valid], delta)
        gap = ig.ev.mg.clearance(paths, obs.action[i])
        w = expit((-.001-gap)/.02)*prior[i, valid, None, None]
        rows.append(moments(w, delta[2]@obs.action[i].T, app))
        ctx.append(app.mean(0))
        mass.append(w.sum(0).T)
        local.append(ig.pool(w, app).reshape(34, 4, 7)[..., 1:])
        if i % 10 == 0:
            print('history', i+1, flush=True)
    m, g, local = np.array(mass), np.array(ctx), np.array(local)
    gate = m/(1.+m)
    product = gate[..., None]*g[:, None, None]
    check(np.allclose(np.log1p(m), old['design_mass'], atol=1.e-10, rtol=0.) and
          np.allclose(product, old['design_global_mean'].reshape(89, 34, 4, 13)[..., 7:],
                      atol=1.e-10, rtol=0.) and
          np.allclose(local, old['design_full'].reshape(89, 34, 4, 13)[..., 7:],
                      atol=1.e-10, rtol=0.), 'M63 alignment')
    return dict(gate=gate, context=g, residual=local-product, moment=np.array(rows),
                motion=old['design_motion']), x['action']


def rotate(group):
    ids = np.arange(len(group))
    order = np.tile(ids, (3, 1))
    valid = np.zeros_like(order, bool)
    for k in np.unique(group):
        rows = ids[group == k]
        check(len(rows) in (3, 4), 'event size')
        for i in range(len(rows)-1):
            order[i, rows] = np.roll(rows, -i-1)
            valid[i, rows] = True
    check((order[valid] != np.broadcast_to(ids, order.shape)[valid]).all(), 'same history')
    return order, valid


def join(*xs):
    return np.concatenate([x.reshape(*x.shape[:2], -1) for x in xs], axis=-1)


def design(data, centre, index):
    g, motion = data['gate'], data['motion']
    ctx = data['context'][index]
    raw = np.broadcast_to(ctx[:, None], (*g.shape[:2], ctx.shape[1]))
    both = join(motion, g, raw)
    cross = join(both, g[..., None]*(ctx-centre)[:, None, None])
    local = join(cross, data['residual'])
    moment = data['moment']
    margin = join(local, moment[..., :-12])
    return dict(gate=join(motion, g), history=join(motion, raw), both=both, interaction=cross,
                residual=local, marginal=margin, paired=join(margin, moment[..., -12:-6]),
                rotated=join(margin, moment[..., -6:]),
                original=join(np.concatenate([motion.reshape(*g.shape, 7),
                                              g[..., None]*ctx[:, None, None]], -1)))

def train(data, z):
    y, fold, group = z['active_block'], z['fold'], z['group']
    index, valid = rotate(group)
    ids = np.arange(len(group))
    scores, params, diagnostics, swaps = {}, {}, {}, {}
    for f in range(4):
        t = fold == f
        check(not set(z['component'][t]) & set(z['component'][~t]), 'asset leakage')
        centre = data['context'][~t].mean(0)
        params.setdefault('centre', []).append(centre)
        main = design(data, centre, ids)
        for name, x in main.items():
            coef, stats = ig.fit(x[~t], y[~t])
            params.setdefault('coef_'+name, []).append(coef)
            train_x = x[~t].reshape(-1, x.shape[-1])
            rank = np.linalg.matrix_rank(train_x-train_x.mean(0))
            diagnostics.setdefault(name, []).append(stats+[int(rank), x.shape[-1]])
            def store(key, feat):
                scores.setdefault(key, np.full(y.shape, np.nan))[t] = coef[0]+feat[t]@coef[1:]
            store(name, x)
            if name == 'paired':
                store('moved', main['rotated'])
            if name in ('original', 'interaction', 'both'):
                changed = swaps.setdefault(name, np.full((3, *y.shape), np.nan))
                for j, perm in enumerate(index):
                    altered = design(data, centre, perm)[name]
                    changed[j, t] = coef[0]+altered[t]@coef[1:]
                store(name+'_swap', design(data, centre, index[0])[name])
    check(all(np.isfinite(x).all() for x in [*scores.values(), *swaps.values()]), 'scores')
    stats = {}
    for k, v in swaps.items():
        avg = lambda x: float(((x*valid[..., None]).sum(0)/valid.sum(0)[:, None]).mean())
        stats[k] = [avg((expit(v)-y)**2), avg(np.logaddexp(0., v)-y*v),
                    avg(abs(v-scores[k]) > 1.e-10)]
    return scores, {**{k: np.array(v) for k, v in params.items()},
                    **{'swap_'+k: v for k, v in swaps.items()}, 'valid': valid, 'index': index}, diagnostics, stats


def compare(z, scores, action):
    y = z['active_block']
    length = np.linalg.norm(action, axis=-1)
    h, a, b = np.where((y & ~z['fixed_block'])[:, :, None] & ~z['y'][:, None, :] &
                       (np.abs(length[:, :, None]-length[:, None, :]) <= 1.e-6))
    keep = (a >= 2) & (b >= 2)
    rows = {}
    for name, s in scores.items():
        diff = (s[h, a]-s[h, b])[keep]
        rows[name] = [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())]
    result = {}
    for baseline, method in [('motion', 'gate'), ('gate', 'original'), ('both', 'interaction'),
                             ('interaction', 'residual'), ('marginal', 'paired'),
                             ('rotated', 'paired'), ('moved', 'paired'), ('original', 'paired')]:
        x, v = scores[baseline], scores[method]
        def losses(s):
            return np.stack([(expit(s)-y)**2, np.logaddexp(0., s)-y*s], axis=-1)
        delta = losses(x)-losses(v)
        parts = []
        for comp in np.unique(z['component']):
            m = z['component'] == comp
            parts.append([int(comp), *delta[m].mean((0, 1)).tolist(),
                          *delta[~m].mean((0, 1)).tolist()])
        result[baseline+'_to_'+method] = dict(changed=int((abs(x-v) > 1.e-10).sum()),
                                               components=parts)
    return rows, result


def main(out, data, bank, prev):
    with (load(out, bank, hc.sc.gf.BANK) as cache,
          ig.pp.artifact(out, prev, PIN, 'predictions.npz') as old):
        z = {k: old[k] for k in ('ids', 'component', 'fold', 'group', 'linked', 'active_block',
                                 'fixed_block', 'contact', 'y', 'base', 'pre', 'coverage')}
        fields, action = inputs(data, cache, old)
        scores, saved, diagnostics, stats = train(fields, z)
        for k in ('motion', 'geometry', 'full', 'global_mean', 'roll'):
            scores[k] = old[k]
    error = float(np.max(abs(scores['original']-scores['global_mean'])))
    check(error < 1.e-5 and np.array_equal(scores['original'] >= 0., scores['global_mean'] >= 0.),
          'prior global replay '+str(error))
    near, effects = compare(z, scores, action)
    report = ig.evaluate(z, scores, action)
    sha = save(out, 'predictions.npz', **z, **scores, **saved,
               **{'raw_'+k: v for k, v in fields.items()})
    seal(out, files={'predictions.npz': sha}, script=digest(Path(__file__)), bank=hc.sc.gf.BANK,
         prev=PIN, inputs=digest(data/'done.json'), diagnostics=diagnostics, swaps=stats,
         near=near, effects=effects, error=error, zero=int((fields['gate'] == 0.).sum()),
         **report, scope='M63 development roster. Effects are baseline minus method for component '
         'Brier/NLL then deleted-component Brier/NLL without refit. Swaps average other histories '
         'for each original. No decision or query.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
