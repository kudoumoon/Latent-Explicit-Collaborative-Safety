"""M68. Decouple gate and motion matching inputs. Fit only on F3, transfer as-is."""
from pathlib import Path
import sys
import json

import numpy as np
from scipy.optimize import minimize

from . import event_teach as et
from .leverage import check, digest, load, seal, pinned, OWNER
from .signature_targets import save

er, eh, ig, hc = et.er, et.eh, et.ig, et.hc
PIN = 'ee181173c66b91443ec81aa0410ac6af9be75a917d5ad1d3b855ec9aff9b19d1'
ARMS = {
    'full': ('global_mean', 'full'),
    'reverse': ('full', 'global_mean'),
    'local': ('full', 'full'),
    'global': ('global_mean', 'global_mean'),
    'motion': ('motion', 'motion'),
    'geometry': ('geometry', 'geometry'),
    'shift': ('global_mean', 'shift'),
    'motion_route': ('global_mean', 'motion'),
    'local_motion_route': ('full', 'motion'),
}
TRAIN = {**ARMS, **{name+'_plain': ARMS[name] for name in ('full', 'reverse', 'local', 'global')}}
ALL = (*TRAIN, 'roll')


def packed(gate, route):
    """Disjoint columns. Both views carry an intercept."""
    d, m = gate.shape[-1], route.shape[-1]
    take = np.r_[np.arange(5+d), 5+d+m+3*d+np.arange(3*m)]
    return np.concatenate([gate, route], axis=-1), take


def embed(v, take):
    p = np.zeros(take[-1]+1)
    p[take] = v
    return p


def reduced(v, take, x, w, y, aux):
    loss, grad = et.objective(embed(v, take), x, w, y, 'local', aux)
    return loss, grad[take]


def fit(gate, route, w, y, prior, labels, valid, same):
    if same:
        check(np.array_equal(gate, route), 'control inputs')
        aux = None if labels is None else et.targets(gate, w, prior, labels, valid, 'local')
        return et.fit(gate, w, y, 'local', aux)
    x, take = packed(gate, route)
    aux = None if labels is None else et.targets(x, w, prior, labels, valid, 'local')
    rate = y.mean()
    init = np.r_[np.log(rate/(1.-rate)), np.full(4, np.log(np.expm1(1.))), np.zeros(len(take)-5)]
    opt = minimize(reduced, init, args=(take, x, w, y, aux), jac=True, method='L-BFGS-B',
                   bounds=[(None, None)]+[(-30., 30.)]*4+[(None, None)]*(len(take)-5),
                   options=dict(maxiter=600, maxcor=40, gtol=1.e-8, ftol=1.e-13))
    projected = opt.x-opt.jac
    projected[1:5] = np.clip(projected[1:5], -30., 30.)
    err = float(abs(opt.x-projected).max())
    check(opt.success and err < 1.e-5, str((opt.message, opt.nit, err)))
    base = reduced(opt.x, take, x, w, y, None)[0]
    return er.physical_params(opt.x, 'local'), [int(opt.nit), err, float(base), float(opt.fun-base)]


def predict(gate, route, w, theta):
    x, take = packed(gate, route)
    return er.model(embed(theta, take), x, w, 'local')


def normalize(raw, norm):
    mean, scale = norm
    x = np.tanh((raw-mean)*scale)
    return np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)


def train(o, index, valid, raw, prior, support, truth, rows, ref):
    f3 = np.arange(39)
    fold = o['fold'][rows]
    bank = eh.selection(index, rows, o['fold'], None, False)
    check(np.array_equal(index[bank], np.column_stack([rows, fold])), 'test bank')
    z = dict(bank_row=bank, rows=rows, ids=o['ids'][rows], fold=fold, valid=valid[rows],
             active_block=o['active_block'][rows], family=o['component'][rows])
    history = {k: [] for k in TRAIN}
    for f in range(4):
        use = f3[o['fold'][f3] != f]
        te = fold == f
        check(not np.intersect1d(o['component'][use], z['family'][te]).size, 'training assets')
        take = eh.selection(index, use, o['fold'], f, True)
        check((index[take, 1] == f).all() and (index[bank[te], 1] == f).all(), 'fixed fold')
        norms = {k: eh.standardize(raw[k][take], valid[use]) for k in set(sum(TRAIN.values(), ()))}
        for k, norm in norms.items():
            z[f'{k}_standard_{f}'] = np.array(norm)
        for src in ('hy', 'geometry'):
            tw = support[src][take]
            ew = support[src][bank[te]]
            for key, (g, r) in TRAIN.items():
                if (src == 'geometry') != (key == 'geometry'):
                    continue
                label = None if key.endswith('_plain') else truth[use].transpose(0, 2, 1)
                theta, diag = fit(normalize(raw[g][take], norms[g]), normalize(raw[r][take], norms[r]),
                                  tw, o['active_block'][use], prior[take], label, valid[use], g == r)
                z[f'{key}_theta_{f}'] = theta
                history[key].append(diag)
                if key in ('local', 'global', 'motion', 'geometry', 'local_plain'):
                    old = {'local': 'teach', 'global': 'global_mean', 'local_plain': 'none'}.get(key, key)
                    check(np.allclose(theta, ref[f'{old}_theta_{f}'], atol=1.e-9, rtol=0.), 'coef replay')
                xg = normalize(raw[g][bank[te]], norms[g])
                for k in ([key, 'roll'] if key == 'full' else [key]):
                    xr = normalize(raw['shift' if k == 'roll' else r][bank[te]], norms[r])
                    s, c, _, pi = predict(xg, xr, ew, theta)
                    for suffix, val in [('', s), ('_gate', c*z['valid'][te]), ('_pi', pi)]:
                        z.setdefault(k+suffix, np.full((len(rows), *val.shape[1:]), np.nan))[te] = val
                print(f, key, diag, flush=True)
            del tw, ew
    check(all(np.isfinite(a).all() for a in z.values()), 'incomplete')
    check(np.array_equal(z['full_gate'], z['roll_gate']), 'intervention changed gate')
    for key, old in [('local', 'teach'), ('global', 'global_mean'), ('motion', 'motion'),
                     ('local_plain', 'none'), ('geometry', 'geometry')]:
        for suffix in ('', '_gate', '_pi'):
            check(np.allclose(z[key+suffix][:39], ref[old+suffix], atol=1.e-9, rtol=0.), key+suffix)
    return z, history

def physical(z, support, prior, truth, o, mixed):
    h, p, a, b = mixed.T
    check(len(h) == 2236 and (truth[h, a, p] == 0).all() and (truth[h, b, p] == 1).all(), 'pairs')
    j = z['bank_row'][h]
    report = {}
    for name in ALL:
        w = support['geometry' if name == 'geometry' else 'hy']
        pi = z[name+'_pi']
        key = 'full' if name == 'roll' else name
        diff = w[j, p, :, a]/prior[j, p, None]-w[j, p, :, b]/prior[j, p, None]
        delta = z[name+'_mixed'] = np.einsum('il,il->i', pi[h, p], diff)
        top, drop = [], []
        for i, r in enumerate(z['bank_row'][:39]):
            theta = z[f'{key}_theta_{z["fold"][i]}']
            d, s = er.drops(w[r], z[name+'_gate'][i], theta, pi[i])
            check(np.allclose(z[name][i], s, rtol=0., atol=1.e-9), 'deletion replay')
            valid = np.flatnonzero(z['valid'][i])
            order = valid[np.argsort(-d[valid], axis=0, kind='stable')[:4]].T
            top.append(order)
            drop.append(d[order[:, 0], np.arange(34)])
        z[name+'_top'] = np.array(top)
        z[name+'_drop'] = np.array(drop)
        hit = np.take_along_axis(truth, z[name+'_top'], 2) == 0
        score = z[name][:39]
        yes = score >= 0.
        joint = yes & hit[:, :, 0]
        z[name+'_joint'] = joint
        report[name] = dict(first=int(hit[:, :, 0].sum()), four=int(hit.any(2).sum()),
                            joint=int(joint.sum()), lost=int((joint & (score < drop)).sum()),
                            errors=er.alarm_counts(yes, o),
                            mixed=[int((delta > 0.).sum()), int((delta == 0.).sum()), len(h)])
    return report


def equal_length(state, action, scores):
    active = state['active_block'] & ~state['fixed_block']
    length = np.linalg.norm(action.astype(float), axis=-1)
    i, a, b = np.where(active[:, :, None] & ~state['y'][:, None, :] &
                       (abs(length[:, :, None]-length[:, None, :]) <= 1.e-6))
    sel = (a >= 2) & (b >= 2)
    def rank(s):
        d = (s[i, a]-s[i, b])[sel]
        return [int((d > 0.).sum()), int((d == 0.).sum()), len(d)]
    return {k: rank(s) for k, s in scores.items()}


def changed(z, old, new):
    joint = z[old+'_joint'] != z[new+'_joint']
    return [[int(i), int(a), int(z[old+'_top'][i, a, 0]), int(z[new+'_top'][i, a, 0]),
             float(z[old][i, a]), float(z[new][i, a]), int(z[new+'_joint'][i, a])]
            for i, a in zip(*np.where(joint))]


def main(out, data, bank, owner, exposure, site, prev, moment):
    check(pinned(out, exposure) == eh.EXPOSURE, 'exposure')
    receipt = json.loads((exposure/'done.json').read_bytes())
    support = {}
    for arm in ('hy', 'geometry'):
        name = arm+'.npy'
        check(digest(exposure/name) == receipt['files'][name], 'weights')
        support[arm] = np.load(exposure/name, mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'linked',
                                     'fixed_block', 'contact', 'y')}
        ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)), 'ids')
        index, valid = src['index'], src['valid']
        prior = src['source'].astype(float).mean(1)
        raw = eh.inputs(src)
    aux = np.flatnonzero(~o['linked'])
    rows = np.r_[np.arange(39), aux]
    check(len(aux) == 89 and not np.intersect1d(o['component'][aux], o['component'][:39]).size,
          'transfer isolation')
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
        for k in ('fold', 'component', 'contact'):
            check(np.array_equal(o[k][:39], sites[k]), k)
        truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None], sites['lower_m'], sites['upper_m'])
    with ig.pp.artifact(out, prev, PIN, 'physical.npz') as ref:
        z, fits = train(o, index, valid, raw, prior, support, truth, rows, ref)
        physical_scores = physical(z, support, prior, truth, o, ref['mixed'])
    with ig.pp.artifact(out, moment, eh.M64, 'predictions.npz') as m64:
        state = {k: m64[k] for k in (*o, 'group', 'base', 'pre', 'coverage')}
        check(all(np.array_equal(state[k], o[k][aux]) for k in o), 'transfer rows')
        scores = {k: z[k][39:] for k in ALL}
        scores.update({'m64_'+k: m64[k] for k in ('gate', 'motion', 'geometry')})
    action = public['action'][ids[aux]]
    transfer = ig.evaluate(state, scores, action)
    for k in scores:
        z['quota_'+k] = state['quota_'+k]
    transfer['micron'] = equal_length(state, action, scores)
    curves = dict(f3=er.by_component(dict(family=z['family'][:39], active_block=z['active_block'][:39]),
                                     {k: z[k][:39] for k in ALL}),
                  transfer=er.by_component(dict(family=z['family'][39:], active_block=z['active_block'][39:]),
                                           scores))
    changes = {k: changed(z, 'global', k) for k in ALL}
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, prev=PIN, exposure=eh.EXPOSURE,
         moment=eh.M64, fits=fits, paths=physical_scores, curves=curves, changes=changes,
         transfer=transfer, scope='F3 training only. F3 errors active only/both/fixed only/free/contact. '
         'Transfer active only/fixed only/both/free/contact. M64 fits on transfer panel. Development alerts only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
