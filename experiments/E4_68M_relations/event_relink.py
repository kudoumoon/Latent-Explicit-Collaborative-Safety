"""M66. OUT DATA BANK OWNER EXPOSURE SITE M64 M65. Fixed and adaptive readout."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from . import event_hazard as eh
from .leverage import check, load, pinned, digest, seal, OWNER
from .signature_targets import save

ig, hc = eh.ig, eh.hc
PIN = 'ed419933ebda88644e0cf64ad8e2931fb07327601afc2ba305c3113de0843d42'
ARMS = (*eh.FIT, 'frozen', 'shared', 'local', 'local_motion', 'local_global_mean', 'local_shift')


def model(theta, x, support, mode, old=None):
    width = x.shape[-1]
    c = old if old is not None else expit(x@theta[5:5+width])
    if mode == 'sum':
        mass = np.einsum('hp,hpla->hla', c, support)
        return theta[0]+theta[1:5]@np.log1p(mass), c, mass, None
    features = x[..., :1] if mode == 'shared' else x
    logits = features@theta[5+width:].reshape(-1, 3)
    pi = softmax(np.concatenate([logits, np.zeros_like(logits[..., :1])], axis=-1), axis=-1)
    mass = np.einsum('hpl,hpla->ha', c[..., None]*pi, support)
    return theta[0]+theta[1]*np.log1p(mass), c, mass, pi


def objective(theta, x, support, y, mode, old=None):
    score, c, mass, pi = model(theta, x, support, mode, old)
    loss = np.mean(np.logaddexp(0., score)-y*score)
    d = (expit(score)-y)/y.size
    grad = np.zeros_like(theta)
    grad[0] = d.sum()
    if pi is None:
        grad[1:5] = np.einsum('ha,hla->l', d, np.log1p(mass))
        if old is not None:
            return loss, grad
        slope = d[:, None]*theta[1:5, None]/(1.+mass)
        dc = np.einsum('hla,hpla->hp', slope, support)
    else:
        grad[1] = (d*np.log1p(mass)).sum()
        slope = d*theta[1]/(1.+mass)
        direction = np.einsum('ha,hpla->hpl', slope, support)
        dc = (direction*pi).sum(-1)
        dpi = (direction-dc[..., None])*pi*c[..., None]
        features = x[..., :1] if mode == 'shared' else x
        grad[5+x.shape[-1]:] = np.einsum('hpd,hpl->dl', features, dpi[..., :3]).ravel()
    grad[5:5+x.shape[-1]] = np.einsum('hp,hpd->d', dc*c*(1.-c), x)
    grad[5:] += .001*theta[5:]
    return loss+.0005*(theta[5:]@theta[5:]), grad


def physical_params(v, mode):
    p = v.copy()
    p[1:5] = np.logaddexp(0., v[1:5])
    if mode != 'sum':
        p[2:5] = 0.
    return p


def smooth(v, x, support, y, mode, old=None):
    loss, grad = objective(physical_params(v, mode), x, support, y, mode, old)
    grad[1:5] *= expit(v[1:5])
    return loss, grad


def fit(x, support, y, mode, old=None):
    size = 0 if old is not None else x.shape[-1]
    extra = dict(sum=0, shared=3, local=3*size)[mode]
    rate = y.mean()
    theta = np.r_[np.log(rate/(1.-rate)), np.full(4, np.log(np.expm1(1.))),
                  np.zeros(size+extra)]
    opt = minimize(smooth, theta, args=(x, support, y, mode, old),
                   method='L-BFGS-B', jac=True, options=dict(maxiter=600, maxcor=40,
                                                          gtol=1.e-8, ftol=1.e-13),
                   bounds=[(None, None)]+[(-30., 30.)]*4+[(None, None)]*(size+extra))
    projected = opt.x-opt.jac
    projected[1:5] = np.clip(projected[1:5], -30., 30.)
    err = float(abs(opt.x-projected).max())
    check(opt.success and err < 1.e-5, str((opt.message, opt.nit, err)))
    return physical_params(opt.x, mode), [int(opt.nit), err, float(opt.fun)]


def drops(w, c, theta, pi):
    if pi is None:
        parts = w*c[:, None, None]
        m = parts.sum(0)
        dr = -np.log1p(-parts/(1.+m))
        return np.einsum('pla,l->pa', dr, theta[1:5]), theta[0]+theta[1:5]@np.log1p(m)
    parts = np.einsum('pl,pla->pa', pi*c[:, None], w)
    m = parts.sum(0)
    return -theta[1]*np.log1p(-parts/(1.+m)), theta[0]+theta[1]*np.log1p(m)


def train(raw, support, index, valid, rows, o, f3, prior):
    y, fold, comp = o['active_block'][rows], o['fold'][rows], o['component'][rows]
    z = dict(ids=o['ids'][rows], bank_row=prior['bank_row'], family=comp, fold=fold,
             valid=valid[rows], rows=rows, active_block=y)
    check(np.array_equal(z['ids'], prior['ids']), 'history')
    history = {name: [] for name in ARMS}
    for f in range(4):
        te = fold == f
        tr = ~te
        check(not np.intersect1d(comp[tr], comp[te]).size, 'asset leakage')
        take = eh.selection(index, rows, o['fold'], f, f3)
        check(np.array_equal(take[te], z['bank_row'][te]), 'bank')
        for arm in ('geometry', 'hy'):
            train_w, test_w = support[arm][take[tr]], support[arm][take[te]]
            for name in ARMS:
                if (name == 'geometry') != (arm == 'geometry'):
                    continue
                field = 'full' if name in ('local', 'shared', 'frozen') else name.removeprefix('local_')
                mode = 'local' if name.startswith('local') else 'shared' if name == 'shared' else 'sum'
                mean, scale = eh.standardize(raw[field][take[tr]], z['valid'][tr])
                def features(k, pos):
                    x = np.tanh((raw[k][take[pos]]-mean)*scale)
                    return np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=-1)
                x = features(field, tr)
                gate = None
                if name == 'frozen':
                    theta = prior[f'full_coef_{f}']
                    check(np.array_equal(theta[18:], np.r_[mean, scale]), 'frozen moments')
                    gate = expit(x@theta[5:18])
                theta, diag = fit(x, train_w, y[tr], mode, gate)
                history[name].append(diag)
                z[f'{name}_theta_{f}'] = theta
                z[f'{name}_norm_{f}'] = np.r_[mean, scale]
                for key in ([name, 'roll' if mode == 'sum' else 'local_roll']
                            if name in ('full', 'local') else [name]):
                    tx = features('shift' if key.endswith('roll') else field, te)
                    old = prior['full_gate'][te] if name == 'frozen' else None
                    s, c, m, pi = model(theta, tx, test_w, mode, old)
                    for suffix, value in [('', s), ('_gate', c*z['valid'][te]), ('_pi', pi)]:
                        if value is not None:
                            z.setdefault(key+suffix, np.full((len(y), *value.shape[1:]), np.nan))[te] = value
                print('F3' if f3 else 'expanded', f, name, diag, flush=True)
            del train_w, test_w
    check(all(np.isfinite(v).all() for v in z.values()), 'complete')
    return z, history

def score(z, support, truth, original):
    y = z['active_block']
    report = {}
    random = np.random.default_rng(6501)
    z['random'] = np.stack([random.choice(np.flatnonzero(v), 34) for v in z['valid']])
    for key in (*ARMS, 'roll', 'local_roll'):
        top, effects, ceilings, matches = [], [], [], []
        name = dict(roll='full', local_roll='local').get(key, key)
        for i, j in enumerate(z['bank_row']):
            w = support['geometry' if key == 'geometry' else 'hy'][j]
            pi = z[key+'_pi'][i] if key+'_pi' in z else None
            t = z[f'{name}_theta_{z["fold"][i]}']
            delta, s = drops(w, z[key+'_gate'][i], t, pi)
            check(np.allclose(s, z[key][i], atol=1.e-9, rtol=0.), 'replay')
            idx = np.flatnonzero(z['valid'][i])
            order = idx[np.argsort(-delta[idx], axis=0, kind='stable')[:4]].T
            top.append(order)
            raw = w.sum(1)
            cols = np.arange(34)
            points = np.stack([order[:, 0], idx[raw[idx].argmax(0)], z['random'][i]], axis=1)
            effects.append(delta[points, cols[:, None]])
            ceilings.append(drops(w, np.ones(len(w)), t, pi)[1])
            if truth is not None:
                for a in np.where((truth[i] == 0).any(1))[0]:
                    pos = idx[truth[i, a, idx] == 0]
                    p = pos[raw[pos, a].argmax()]
                    for cat in (1, 3):
                        neg = idx[truth[i, a, idx] == cat]
                        if not len(neg):
                            continue
                        q = neg[np.abs(raw[neg, a]-raw[p, a]).argmin()]
                        scale = max(raw[p, a], raw[q, a])
                        gap = abs(raw[p, a]-raw[q, a])/scale if scale else 0.
                        matches.append([i, a, cat, p, q, gap, delta[p, a]-delta[q, a],
                                        w[p, 3, a]-w[q, 3, a], raw[p, a]-raw[q, a]])
        logits = z[key]
        z[key+'_top'] = np.array(top)
        z[key+'_effects'] = np.array(effects)
        cap = z[key+'_cap'] = np.array(ceilings)
        check((cap >= logits-1.e-9).all(), 'bounds')
        yes = logits >= 0.
        lost = yes[..., None] & (logits[..., None]-effects < 0.)
        data = report[key] = dict(impossible=int((y & (cap < 0.)).sum()),
                                  lost=lost.sum((0, 1)).tolist(), lost_true=(lost & y[..., None]).sum((0, 1)).tolist(),
                                  one=float(max(expit(x[0]+x[1:5].sum()*np.log(2.))
                                            for x in [z[f'{name}_theta_{f}'] for f in range(4)])))
        if truth is not None:
            known = (truth == 0).any(-1)
            tags = np.take_along_axis(truth, z[key+'_top'], 2)
            data.update(first=np.bincount(tags[known][:, 0], minlength=4).tolist(),
                        four=int((tags == 0).any(2).sum()), joint=int((yes & (tags[:, :, 0] == 0)).sum()),
                        absent=int((yes & y & ~known).sum()), errors=alarm_counts(yes, original))
            z[key+'_match'] = np.asarray(matches)
            for cat, field in [(1, 'sep'), (3, 'bg')]:
                selected = np.array([r for r in matches if r[2] == cat and r[5] <= .1])
                data[field] = [len(selected), *(selected[:, 6:] > 0).sum(0).tolist()]
    return report


def alarm_counts(yes, o):
    a, f, t = [o[k][:39] for k in ['active_block', 'fixed_block', 'contact']]
    return [int((yes & m).sum()) for m in (a & ~f, a & f, ~a & f, ~(a | f | t), t)]


def by_component(z, scores):
    y = z['active_block']
    result = {}
    for k, s in scores.items():
        loss = np.stack([(expit(s)-y)**2, np.logaddexp(0., s)-s*y], axis=-1)
        rows = []
        for group in np.unique(z['family']):
            keep = z['family'] == group
            rows.append([int(group), int(keep.sum()), *loss[keep].mean((0, 1)).tolist(),
                         *loss[~keep].mean((0, 1)).tolist()])
        result[k] = dict(overall=loss.mean((0, 1)).tolist(), parts=rows)
    return result


def main(out, data, bank, owner, exposure, site, prev, hazard):
    check(pinned(out, exposure) == eh.EXPOSURE, 'exposure')
    receipt = json.loads((exposure/'done.json').read_bytes())
    support = {}
    for arm in ('hy', 'geometry'):
        name = arm+'.npy'
        check(digest(exposure/name) == receipt['files'][name], 'weights')
        support[arm] = np.load(exposure/name, mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        index, valid = src['index'], src['valid']
        o = {k: owners[k] for k in ('ids', 'linked', 'active_block', 'fold', 'component',
                                     'fixed_block', 'contact')}
        ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']), 'input order')
        raw = eh.inputs(src)
    remote, f3 = np.flatnonzero(~o['linked']), np.arange(39)
    check(len(remote) == 89 and not set(o['component'][remote]) & set(o['component'][f3]), 'scope')
    results, curves, fits, files = {}, {}, {}, {}
    for key, rows, path in [('expanded', remote, 'predictions.npz'), ('f3', f3, 'physical.npz')]:
        with ig.pp.artifact(out, hazard, PIN, path) as prior:
            z, diagnostics = train(raw, support, index, valid, rows, o, key == 'f3', prior)
            scores = {k: z[k] for k in (*ARMS, 'roll', 'local_roll')}
            scores.update({'m65_'+k: prior[k] for k in eh.ALL})
        truth = None
        if key == 'expanded':
            with ig.pp.artifact(out, prev, eh.M64, 'predictions.npz') as old:
                state = {k: old[k] for k in ('ids', 'component', 'group', 'fold', 'linked',
                                              'active_block', 'fixed_block', 'contact', 'y',
                                              'base', 'pre', 'coverage')}
                scores.update({'m64_'+k: old[k] for k in ['motion', 'geometry', 'gate', 'original']})
                action = public['action'][ids[rows]]
                report = ig.evaluate(state, scores, action)
                for k in scores:
                    z['quota_'+k] = state['quota_'+k]
        else:
            with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
                truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None],
                                               sites['lower_m'], sites['upper_m'])
        results[key] = score(z, support, truth, o)
        curves[key] = by_component(z, scores)
        fits[key] = diagnostics
        files[path] = save(out, path, **z)
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, prev=eh.M64, exposure=eh.EXPOSURE,
         prior=PIN, fits=fits, paths=results, curves=curves, **report,
         scope='Development only. Errors: active only, both, fixed only, free, contact. '
         'Near: n, wins learned, 12, raw. Cap holds mixture fixed. No permission changes.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
