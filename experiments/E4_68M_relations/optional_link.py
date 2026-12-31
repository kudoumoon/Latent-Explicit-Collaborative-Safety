"""M38. Train a correspondence law that can put mass outside the sampled sites.
OUT DATA TRANSFER DENSITY SITE CLOCK CAP B1 B2 B9 B10. Train on F3 folds only.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_consequence as al
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

LABEL_RADIUS = .020
MODES = ('forced', 'mask', 'direct', 'uniform', 'local')
ARMS = al.ARMS


def proximity(delta, target, valid):
    check(valid.any(-1).all() and torch.isfinite(target).all(), 'valid training anchors')
    d2 = (delta.double()-target.double()[..., None, :]).square().sum(-1)
    return d2.masked_fill(~valid, torch.inf).amin(-1) <= LABEL_RADIUS**2


def optional(x, valid):
    # An extra alternative with no fixed coordinate. The bias is relative to all edges.
    check(x.shape[:-1] == valid.shape, 'feature support')
    edge = torch.cat((x, torch.zeros_like(x[..., :1])), -1)
    outside = torch.zeros_like(edge[..., :1, :])
    outside[..., -1] = 1.
    return torch.cat((edge, outside), -2), torch.cat((valid, torch.ones_like(valid[..., :1])), -1)


def fit(x, valid, label, near, mass):
    inc = near.double()*mass
    check(inc.sum() > 0 and (~near).any(), 'no contrast')
    indexed = al.density.fit(x[near], valid[near], label[near], inc[near])
    features, observed = optional(x, valid)
    target = torch.cat((label*near[..., None], (~near).double()[..., None]), -1)
    full = al.density.fit(features, observed, target, mass)
    return indexed, full


def project(x, valid, weights):
    """Conditional correspondence given a match, and marginal probability of a match."""
    logits = x @ weights[:-1]
    cond = al.transfer.rf.normalise(logits, valid)
    total = logits.masked_fill(~valid, -torch.inf).logsumexp(-1)
    return cond, (total-weights[-1]).sigmoid()


def relay(xyz, present, delta, prob, index, rate):
    """Conditional estimate with shared local motion when no direct link is likely.

    Exclude self from the kernel. No other neighbour means exactly the direct motion.
    The reliability value is not a clearance certificate.
    """
    check((prob[present] > 0).all() and (prob[~present] == 0).all(), 'correspondence mass')
    key = index.clamp_min(0)
    sq = (xyz[:, None]-xyz[key]).double().square().sum(-1)
    others = index != torch.arange(len(index), device=index.device)[:, None]
    weight = torch.exp(-sq/(2*(al.c.R/2)**2))*(index >= 0)*others
    def mix(gate):
        pool = weight[None]*gate[:, key]
        total = pool.sum(-1, keepdim=True)
        denom = torch.where(total > 0., total, torch.ones_like(total))
        avg = (pool[..., None]*delta[:, key]).sum(-2)/denom
        updated = gate[..., None]*delta+(1.-gate[..., None])*avg
        return torch.where((total > 0.) & present[..., None], updated, delta)
    rate = rate[:, None]
    return mix(rate*present), mix(prob)


def fit_fold(bank, targets, points, meta, density_dir, k, fold, dev):
    mask, past = targets
    tr, te = [np.flatnonzero(v) for v in [fold[:39] != k, fold[:39] == k]]
    hist, site = np.nonzero(mask)
    ix = np.flatnonzero(fold[hist] != k)
    h, s = hist[ix], site[ix]
    check(np.array_equal(np.unique(h), tr), 'fold')
    delta, valid, geom, hy, shifted = [x[ix].to(dev) for x in bank]
    def native(a):
        return torch.as_tensor(a, device=dev, dtype=torch.float32)
    reference = native(past[h, :, s])-native(points[h, s])[:, None]
    near = proximity(delta, reference, valid)
    label = al.density.nearest(delta, reference, valid)
    mass = torch.as_tensor(1./mask.sum(1)[h], device=dev).view(-1, 1).expand_as(near)
    weights = dict(tr=tr, te=te, inference=np.flatnonzero(fold == k))
    weights['rate'] = ((mass*near).sum(0)/mass.sum(0)).cpu().numpy()
    empty = sum(int((~near[h == i].any(0)).sum()) for i in tr)
    summary = dict(count=len(h), available=near.sum(0).cpu().tolist(), empty=empty)
    for arm, visual in zip(ARMS, (torch.zeros_like(hy), hy, shifted), strict=True):
        tag = f'{arm}_6801_{k}'
        base = al.transfer.sf.witness_edit.checkpoint(density_dir, meta, tag, tr, te)
        weights[arm+'_forced'] = base['state']['pair'].cpu().numpy()
        x = al.density.match_features(geom, delta, visual).double()
        runs = fit(x, valid, label, near, mass)
        for name, (w, trace) in zip(('mask', 'open'), runs, strict=True):
            key = arm+'_'+name
            weights[key] = w.cpu().numpy()
            record = np.asarray(trace)
            check(np.isfinite(record).all() and trace[-1][0] <= trace[0][0]+1.e-10, 'fit')
            weights[key+'_log'] = record
            summary[key] = dict(first=trace[0], last=trace[-1], calls=len(trace))
            print('fold', k, key, summary[key], flush=True)
        del x
    return weights, summary


@torch.no_grad()
def evaluate(x, ids, folders, fold, params, valid, dev):
    index = al.transfer.rf.me.align.window(dev)[0]
    values = {a+'_'+m: np.empty((len(ids), 3, 1560, 3), np.float32)
              for a in ARMS for m in MODES}
    for a in ARMS:
        values[a+'_prob'] = np.empty((len(ids), 3, 1560), np.float32)
    for i, (h, raw) in enumerate(al.c.ir.stream(ids, folders)):
        bank, obs = al.inputs(x, raw, h, dev)
        ok = obs.visibility[0]
        usable = bank.valid[0] & ok.any(-1).all(0)
        check(np.array_equal(usable.cpu().numpy(), valid[i]), 'M18 coverage')
        for arm in ARMS:
            fields = al.features(obs, arm).double()
            def weight(m):
                return torch.as_tensor(params[fold[i]][arm+'_'+m], device=dev)
            def estimate(p):
                return (p[..., None]*obs.offset[0]).sum(-2)
            for mode in ('forced', 'mask'):
                p = al.transfer.rf.normalise(fields @ weight(mode), ok)
                values[arm+'_'+mode][i] = estimate(p).float().cpu().numpy()
            p, prob = project(fields, ok, weight('open'))
            delta = estimate(p)
            flat, local = relay(bank.xyz[0], ok.any(-1), delta, prob, index,
                                torch.as_tensor(params[fold[i]]["rate"], device=dev))
            for mode, v in zip(('direct', 'uniform', 'local', 'prob'),
                               (delta, flat, local, prob), strict=True):
                values[arm+'_'+mode][i] = v.float().cpu().numpy()
            del fields
        if i % 10 == 0:
            print('predicted', i+1, flush=True)
    return values


def main(out, data, ref, prior, site, clock, cap, *batches):
    ids, x = al.c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'F3 prefix')
    for folder, pin in [(site, al.c.SITE), (prior, al.transfer.PINS['density']), (clock, al.CLOCK)]:
        check(pinned(out, folder) == pin, 'receipt')
    pins = json.loads((ref/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    for folder, name in [(site, 'sites.npz'), (clock, 'material.npz')]:
        check(digest(folder/name) == json.loads((folder/'done.json').read_bytes())['files'][name],
              'labels')
    with load(out, ref, al.c.ir.PINS['fit']) as z:
        fold, valid = z['fold'][ids], z['valid_site'][ids]
        old = {arm: z[arm+'_6801_delta'][ids] for arm in ARMS}
        check(np.array_equal(ids, np.flatnonzero(z['eligible'])), 'panel')
    with np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj:
        targets = (obj['mask'], obj['past'])
        check(np.array_equal(targets[0], loc['masks_active']) and
              np.array_equal(loc['fold'], fold[:39]), 'target alignment')
    meta = json.loads((prior/'done.json').read_bytes())
    dev = al.c.ir.tr.base.setup()
    folders = (cap, *batches)
    bank = al.observed_set(x, folders, targets[0], dev)
    sub = {k: v[:39] for k, v in x.items()}
    point = al.c.ray.estimate(dict(sub, valid=sub['z'] > 0)).point
    params, fits, files = {}, {}, {}
    for k in range(4):
        params[k], fits[k] = fit_fold(bank, targets, point, meta, prior, k, fold, dev)
        name = f'weights_{k}.npz'
        files[name] = save(out, name, **params[k])
    del bank
    pred = evaluate(x, ids, folders, fold, params, valid, dev)
    drift = {a: float(np.abs(pred[a+'_forced']-old[a]).max()) for a in ARMS}
    check(all(np.isfinite(v).all() for v in pred.values()) and max(drift.values()) <= 1.e-6,
          'forced correspondence replay '+str(drift))
    files['cases.npz'] = save(out, 'cases.npz', ids=ids, fold=fold, **pred)
    seal(out, files=files, script=digest(Path(__file__)), fit=al.c.ir.PINS['fit'],
         prior=al.transfer.PINS['density'], site=al.c.SITE, clock=al.CLOCK, captures=pins, fits=fits,
         replay=drift, radius=LABEL_RADIUS, ridge=al.density.REG, steps=al.density.ITER,
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='F3 proximity to sensed surface only. No claim of material identity or safe release.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
