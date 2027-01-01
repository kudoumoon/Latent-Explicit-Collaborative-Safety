"""M75. Estimate event odds by marginalizing an address or a missing witness."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from . import event_approach as ap
from .event_approach import PARENT, scale, field, bs, ig, ir, hc, save, s
from .leverage import check, pinned, digest, seal


BLOCKS = {'joint': ('joint', 'geometry', 'rgbd'),
          'split': ('split', 'event'), 'shift': ('shifted',), 'fake': ('pseudo',)}
ARMS = sum(BLOCKS.values(), ())


def queries(obs, actions):
    # Unnormalized kernel. Duplicate cells only share the integration measure.
    p = obs.point
    v = p@obs.plane
    height = np.maximum(0., np.linalg.norm(p-v, axis=-1)-.30)
    check(np.allclose(actions@obs.plane, actions, atol=1.e-6, rtol=0.), 'candidate plane')
    terms = [np.ones((len(p), actions.shape[1], p.shape[1]))]
    for t in field.TIMES:
        d = v[:, None]-actions[:, :, None]*t
        terms.append(np.exp(-.5*((d*d).sum(-1)+height[:, None]**2)/.20**2))
    return np.stack(terms, -1)


def target(y, certain, area):
    check(not (certain.any(-1) & ~y).any(), 'positive address without active penetration')
    weight = certain*area[:, None]
    total = weight.sum(-1, keepdims=True)
    r = np.divide(weight, total, out=np.zeros_like(weight), where=total > 0.)
    u = y & ~certain.any(-1)
    check(np.allclose(r.sum(-1)+u, y), 'target mass')
    return r, u


def compute(theta, x, geom, log_area, q):
    """All latent address scores conditional on an active hazard, plus its logit."""
    cut = geom.shape[-1]
    matrix = theta[cut+1:].reshape(x.shape[-1], q.shape[-1])
    projected = x@matrix
    addr = np.einsum('hait,hit->hai', q, projected)+log_area[:, None]
    u = theta[cut]
    norm = np.logaddexp(logsumexp(addr, axis=-1), u)
    return geom@theta[:cut]+norm, addr, u, norm


def objective(theta, x, geom, log_area, q, y, truth, unknown, mode):
    score, addr, u, norm = compute(theta, x, geom, log_area, q)
    cut = geom.shape[-1]
    loss = 0.
    risk_grad = np.zeros_like(score)
    if mode != 'split':
        loss += np.sum(np.logaddexp(0., score)-y*score)
        risk_grad = expit(score)-y
    mass_grad = risk_grad
    supervise = mode != 'event'
    if supervise:
        loss += (y*norm-u*unknown).sum()-np.einsum('hai,hai->', truth, addr)
        mass_grad = risk_grad+y
    grad = np.empty_like(theta)
    grad[:cut] = np.einsum('ha,hag->g', risk_grad, geom)
    grad[cut] = (mass_grad*np.exp(u-norm)).sum()
    alpha = mass_grad[:, :, None]*np.exp(addr-norm[:, :, None])
    if supervise:
        alpha -= truth
        grad[cut] -= unknown.sum()
    local_grad = np.einsum('hai,hait->hit', alpha, q)
    grad[cut+1:] = (x.reshape(-1, x.shape[-1]).T@local_grad.reshape(-1, q.shape[-1])).ravel()
    # Sum loss plus a fixed unit precision quadratic penalty except the event intercept.
    loss += .5*(theta[1:]@theta[1:])
    grad[1:] += theta[1:]
    return loss/y.size, grad/y.size


def fit(x, geom, area, q, y, certain, mode):
    truth, unknown = target(y, certain, area)
    check(unknown.any() and certain.any() and not y.all(), 'class support')
    # A zero observation effect and equal prior masses for addressable / U.
    start = np.zeros(geom.shape[-1]+1+x.shape[-1]*q.shape[-1])
    opt = minimize(objective, start, args=(x, geom, np.log(area), q, y, truth, unknown, mode),
                   method='L-BFGS-B', jac=True,
                   options=dict(maxiter=600, maxcor=20, gtol=1.e-8, ftol=1.e-13))
    err = float(np.abs(opt.jac).max())
    check(opt.success and err < 1.e-6 and np.isfinite(opt.x).all(), str((opt.message, opt.nit, err)))
    return opt.x, [int(opt.nit), err, float(opt.fun)]


def inputs(out, data, core, cache, taps, site):
    check(pinned(out, taps) == bs.CACHE and pinned(out, cache) == scale.CACHE, 'inputs')
    ids, public = ir.public_inputs(data)
    public = {k:v[:39] for k, v in public.items()}
    obs = ap.ray_motion.estimate(dict(public, valid=public['z'] > 0))
    meta = json.loads((cache/'done.json').read_bytes())
    check(meta['data'] == digest(data/'done.json') and
          digest(cache/'geometry.npy') == meta['files']['geometry.npy'], 'geometry')
    geo = np.load(cache/'geometry.npy', allow_pickle=False)[:39]
    check(obs.valid.all() and np.array_equal(ids[:39], np.arange(39)), 'fixed full F3 grid')
    with ig.pp.artifact(out, core, PARENT, 'physical.npz') as base:
        z = {k:base[k][:39] for k in ('family', 'fold', 'active_block', 'fixed_block', 'contact',
                                       'plain', 'baseline', 'reference')}
        z.update(swaps=base['swaps'], alt=base['alt'])
        fake = base['fake'][:39, :, 1:]
        check(np.array_equal(fake, s.motions(obs.action, True)[..., 1:]), 'pseudo')
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as ref:
        check(all(np.array_equal(z[k], ref[l]) for k,l in
                  [('family','component'), ('fold','fold'), ('contact','contact'), ('swaps','swap')])
              and np.array_equal(ref['code'], z['fixed_block'].astype(int)+2*z['active_block']), 'truth')
        truth = hc.sc.gf.sc.cs.classify(ref['masks_active'][:, None], ref['lower_m'], ref['upper_m'])
    pos = truth == 0
    y = z['active_block']
    check(pos.sum() == 4702 and pos.any(-1).sum() == 90 and y.sum() == 96 and
          not (pos.any(-1) & ~y).any(), 'address eligibility')
    check((truth == 1).sum() == 133137 and (truth == 2).sum() == 371 and
          (pos.any(-1) & (truth == 1).any(-1)).sum() == 84, 'rigid bounds')
    hidden = np.empty((39, 1560, 6144))
    meta = json.loads((taps/'done.json').read_bytes())
    for i in range(39):
        name = f'{i:03d}.pt'
        hidden[i] = s.hidden(field.core_taps.read(taps/name, meta['files'][name], meta['shape'][1:]))
    return z, truth, geo, queries(obs, obs.action), queries(obs, fake), hidden, ap.measured(public)


def content(raw, tr):
    # F3 is a complete equal-area pixel grid. Scale computed on the original grid.
    if raw is None:
        return np.ones((len(tr), 1560, 1)), np.ones(1)
    norm = np.sqrt(np.einsum('hij,hij->h', raw, raw)[tr].mean()/raw.shape[1])
    check(np.isfinite(norm) and norm > 0., 'content RMS')
    return np.concatenate([np.ones((*raw.shape[:2], 1)), raw/norm], -1), np.array([norm])

def train(block, z, truth, geo, query, fake, hidden, rgbd):
    fits = {}
    y, folds = z['active_block'], z['fold']
    pos = truth == 0
    n, a, m = pos.shape
    check(np.array_equal(np.unique(folds), np.arange(4)), 'folds')
    area = np.full((n, m), 1./m)
    coverage = []
    for i in range(4):
        tr = folds != i
        check(not np.intersect1d(z['family'][tr], z['family'][~tr]).size, 'train overlap')
        coverage.append([int(tr.sum()), int(y[tr].sum()), int((y[tr] & ~pos[tr].any(-1)).sum())])
    check([c[1:] for c in coverage] == [[71, 6], [63, 4], [77, 2], [77, 6]], 'class coverage')
    arms = BLOCKS[block]
    for name in arms:
        fits[name] = []
        variants = (name, 'roll') if name == 'joint' else (name,)
        for v in variants:
            z[v] = np.full((n, a), np.nan)
            z[v+'_u'] = np.full(n, np.nan)
            z[v+'_addr'] = np.full((n, a, m), np.nan)
            z[v+'_base'] = np.full((n, a), np.nan)
        q = fake if name == 'pseudo' else query
        raw = {'geometry':None, 'rgbd':rgbd}.get(name, hidden)
        mode = name if name in ('event', 'split') else 'joint'
        for f in range(4):
            tr = folds != f
            x, norm = content(raw, tr)
            g, gnorm = scale.features(geo, geo[..., :0], tr)
            if name == 'shifted':
                x = np.roll(x, m//2, axis=1)
            coef, diag = fit(x[tr], g[tr], area[tr], q[tr], y[tr], pos[tr], mode)
            fits[name].append(diag)
            print(name, f, diag, flush=True)
            z[f'{name}_coef_{f}'] = coef
            z[f'{name}_norm_{f}'] = np.r_[gnorm, norm]
            for v in variants:
                test = x[~tr]
                if v == 'roll':
                    test = np.roll(test, m//2, axis=1)
                score, addr, u, lognorm = compute(coef, test, g[~tr], np.log(area[~tr]), q[~tr])
                check(np.allclose(np.exp(addr-lognorm[..., None]).sum(-1)+np.exp(u-lognorm), 1.,
                                  atol=1.e-10, rtol=0.), 'mass')
                z[v][~tr] = z['plain'][~tr] if v == 'split' else score
                z[v+'_addr'][~tr] = addr
                z[v+'_u'][~tr] = u
                z[v+'_base'][~tr] = g[~tr]@coef[:g.shape[-1]]
            del x, test
        if name == 'split':
            check(np.array_equal(z[name], z['plain']), 'risk protection')
        h, _, k, _ = z['swaps'].T
        check(np.array_equal(q[h], q[k]), 'same final query')
    return fits, coverage


def main(block, out, data, core, cache, taps, site):
    torch.set_num_threads(3)
    z, truth, geo, query, fake, hidden, rgbd = inputs(out, data, core, cache, taps, site)
    fits, coverage = train(block, z, truth, geo, query, fake, hidden, rgbd)
    check(all(np.isfinite(v).all() for v in z.values()), 'output')
    sha = save(out, 'distribution.npz', **z)
    seal(out, files={'distribution.npz':sha}, inputs=digest(data/'done.json'), core=PARENT,
         taps=bs.CACHE, site=ig.pp.SITE, cache=scale.CACHE, script=digest(Path(__file__)),
         fits=fits, block=block, coverage=coverage,
         scope='F3 fold-excluded development. No physical decision.')


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
