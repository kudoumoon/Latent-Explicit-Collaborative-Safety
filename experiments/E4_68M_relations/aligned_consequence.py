"""M35. Use action consequences to learn where to read historical observations.

OUT DATA REFERENCE DENSITY SITE CLOCK CAP B1 B2 B9 B10. Restricted to development folds.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import consequence as c, density, transfer, material_model as mm
from .leverage import check, load, digest, pinned, seal
from .signature_targets import save

CLOCK = '22dc0feef9d6538a827186aeaa16c2253d520b47f7477882640a7eb5d0fa4041'
MODES = ('correspond', 'joint', 'physical')
ARMS = ('geometry', 'hy', 'shifted')


def inputs(public, raw, h, dev):
    """One history at a time. Retain M18 feature arithmetic and candidate neighbourhood."""
    sub = {k: v[h:h+1] for k, v in public.items()}
    sub['valid'] = sub['z'] > 0
    bank, obs = transfer.model_inputs(sub, raw, np.arange(1), dev)
    return bank, obs


def features(obs, arm):
    look = density.visual(obs, np.arange(1), arm)
    return density.match_features(obs.geometry, obs.offset, look)[0]


def observed_set(public, cache, active, device):
    # Pool of per-site trainable examples. No unobserved label is substituted.
    fields = []
    for i, (h, raw) in enumerate(c.ir.stream(np.arange(39), cache)):
        check(i == h, 'F3 prefix')
        bank, obs = inputs(public, raw, h, device)
        idx = torch.as_tensor(np.flatnonzero(active[h]), device=device)
        check(bank.valid[0, idx].all() and obs.visibility[0, :, idx].any(-1).all(), 'coverage')
        values = [obs.offset[0], obs.visibility[0], obs.geometry[0],
                  density.visual(obs, np.arange(1), 'hy')[0],
                  density.visual(obs, np.arange(1), 'shifted')[0]]
        fields.append([v.transpose(0, 1).index_select(0, idx).cpu() for v in values])
    return [torch.cat(v) for v in zip(*fields)]


def loss(theta, x, delta, valid, target, point, plane, action, lo, hi, mass, mode):
    """Per-centre time correspondence and the swept interval for all actions."""
    check(mode in MODES, 'mode')
    score = (x @ theta).masked_fill(~valid, -torch.inf)
    logp = score.log_softmax(-1)
    ce = -(target*logp.masked_fill(~valid, 0.)).sum(-1).mean(-1)
    offset = (logp.exp()[..., None]*delta).sum(-2)
    prediction = mm.clearance(point[:, None], offset[:, :, None], plane, action).squeeze(-1)
    interval = (c.violation(prediction, lo, hi)/c.R).square().mean(-1)
    prior = .5*density.REG*theta.square().sum()
    one, two = mass @ ce, mass @ interval
    value = dict(correspond=one, physical=two, joint=one+two)[mode]+prior
    return value, torch.stack([value.detach(), one.detach(), two.detach(), prior.detach()])


def learn(start, args, mode):
    if mode == 'correspond':
        # Carried point, no optimization. Records its gradient in the original objective.
        theta = torch.nn.Parameter(start.clone())
    else:
        theta = torch.nn.Parameter(torch.zeros_like(start))
    optimizer = torch.optim.LBFGS([theta], max_iter=density.ITER, line_search_fn='strong_wolfe',
                                  tolerance_grad=1.e-8, tolerance_change=1.e-11)
    path = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        value, parts = loss(theta, *args, mode)
        value.backward()
        path.append(torch.cat([parts, theta.grad.norm().view(1)]).detach())
        return value

    if mode != 'correspond':
        optimizer.step(closure)
    closure()
    result = torch.stack(path).cpu().numpy()
    check(np.isfinite(result).all() and np.isfinite(theta.detach().cpu().numpy()).all()
          and result[-1, 0] <= result[0, 0]+1.e-10, 'invalid fit')
    return theta.detach(), result, int(optimizer.state[theta].get('n_iter', 0))


def fit_fold(public, bank, targets, meta, density_dir, k, fold, dev):
    tr, te = (np.flatnonzero(mask) for mask in [fold[:39] != k, fold[:39] == k])
    mask, past, lo, hi = targets
    hist, site = np.nonzero(mask)
    ix = np.flatnonzero(fold[hist] != k)
    h, s = hist[ix], site[ix]
    check(np.array_equal(tr, np.unique(h)), 'fold')
    delta, valid, geom, hy, shifted = [x[ix].to(dev) for x in bank]
    source = c.ray.estimate(dict(public, valid=public['z'] > 0))
    def native(a):
        return torch.as_tensor(a, device=dev, dtype=torch.float32)
    def full(a):
        return torch.as_tensor(a, device=dev, dtype=torch.float64)
    point = native(source.point[h, s])
    reference = native(past[h, :, s])-point[:, None]
    label = density.nearest(delta, reference, valid)
    mass = full(1./(len(tr)*mask.sum(1)[h]))
    check(torch.allclose(mass.sum(), mass.new_tensor(1.)), 'per-history normalization')
    common = (delta.double(), valid, label, point.double(), native(source.plane[h]).double(),
              native(source.action[h]).double(), full(lo[h, :, s]), full(hi[h, :, s]), mass)
    weights = dict(tr=tr, te=te, inference=np.flatnonzero(fold == k))
    results = {}
    for arm, appearance in [('geometry', torch.zeros_like(hy)), ('hy', hy), ('shifted', shifted)]:
        x = density.match_features(geom, delta, appearance).double()
        tag = f'{arm}_6801_{k}'
        base = transfer.sf.witness_edit.checkpoint(density_dir, meta, tag, tr, te)
        start = base['state']['pair'].to(dev)
        for mode in MODES:
            param, path, n = learn(start, (x, *common), mode)
            if mode == 'correspond':
                ref = meta['summary'][tag]['match']
                check(abs(path[-1, 0]-ref[0]) < 1.e-7 and abs(path[-1, 4]-ref[1]) < 1.e-6,
                      'match replay '+tag+' '+str(path[-1])+' '+str(ref))
            key = arm+'_'+mode
            weights[key] = param.cpu().numpy()
            weights[key+'_trace'] = path
            results[key] = dict(calls=len(path), iterations=n, first=path[0].tolist(),
                                last=path[-1].tolist())
            print('fold', k, key, 'iterations', n, 'last', path[-1], flush=True)
        del x
    return weights, results


@torch.no_grad()
def evaluate(public, ids, cache, fold, params, valid, dev):
    values = {a+'_'+m: np.empty((len(ids), 3, 1560, 3), np.float32)
              for a in ARMS for m in MODES}
    for i, (h, raw) in enumerate(c.ir.stream(ids, cache)):
        bank, obs = inputs(public, raw, h, dev)
        usable = bank.valid[0] & obs.visibility[0].any(-1).all(0)
        check(np.array_equal(usable.cpu().numpy(), valid[i]), 'M18 coverage')
        for arm in ARMS:
            x = features(obs, arm).double()
            for mode in MODES:
                key = arm+'_'+mode
                coef = torch.as_tensor(params[fold[i]][key], device=dev)
                p = transfer.rf.normalise(x @ coef, obs.visibility[0])
                delta = (p[..., None]*obs.offset[0]).sum(-2)
                values[key][i] = delta.float().cpu().numpy()
            del x
        if i % 10 == 0:
            print('predicted', i+1, flush=True)
    return values


def main(out, data, ref, prior, site, clock, cap, *batches):
    ids, x = c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'F3 prefix')
    for folder, pin in [(site, c.SITE), (prior, transfer.PINS['density']), (clock, CLOCK)]:
        check(pinned(out, folder) == pin, 'receipt')
    pins = json.loads((ref/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    for folder, name in [(site, 'sites.npz'), (clock, 'material.npz')]:
        check(digest(folder/name) == json.loads((folder/'done.json').read_bytes())['files'][name],
              'labels')
    with load(out, ref, c.ir.PINS['fit']) as z:
        fold, valid = z['fold'][ids], z['valid_site'][ids]
        old = {arm: z[arm+'_6801_delta'][ids] for arm in ARMS}
        check(np.array_equal(ids, np.flatnonzero(z['eligible'])), 'panel')
    with np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj:
        targets = (obj['mask'], obj['past'], loc['lower_m'], loc['upper_m'])
        check(np.array_equal(targets[0], loc['masks_active']) and
              np.array_equal(loc['fold'], fold[:39]), 'target alignment')
    meta = json.loads((prior/'done.json').read_bytes())
    dev = c.ir.tr.base.setup()
    folders = (cap, *batches)
    bank = observed_set(x, folders, targets[0], dev)
    tr_x = {k: v[:39] for k, v in x.items()}
    params, fits, files = {}, {}, {}
    for k in range(4):
        w, fits[k] = fit_fold(tr_x, bank, targets, meta, prior, k, fold, dev)
        params[k] = w
        name = f'weights_{k}.npz'
        files[name] = save(out, name, **w)
    del bank
    pred = evaluate(x, ids, folders, fold, params, valid, dev)
    drift = {arm: float(np.abs(pred[arm+'_correspond']-old[arm]).max()) for arm in ARMS}
    check(all(np.isfinite(x).all() for x in pred.values()) and max(drift.values()) <= 1.e-6,
          'motion replay '+str(drift))
    files['cases.npz'] = save(out, 'cases.npz', ids=ids, fold=fold, **pred)
    seal(out, files=files, script=digest(Path(__file__)), fit=c.ir.PINS['fit'],
         prior=transfer.PINS['density'], site=c.SITE, clock=CLOCK, captures=pins, fits=fits,
         replay=drift, ridge=density.REG, steps=density.ITER,
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='Current centre to observed neighbours. Fold-only correspondence and physical labels. '
               'Trace: objective, match CE, mean physical violation squared, regularizer, gradient.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
