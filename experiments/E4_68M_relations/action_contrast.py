"""M42. OUT DATA M35FIT REFERENCE SITE CLOCK CAP B1 B2 B9 B10."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_consequence as al
from .contrast_grid import equal_alt
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

OLDFIT = '463bb0dab9de958bae839cc13801e0aabffabaf55fb79a3780633047b62d76eb'
OLDSCORE = '2fa9056e36f942c8fd1114036b49b44f5616d38efadd8198f22ea524ee976e5c'
ARMS = al.ARMS
MODES = ('joint', 'extra', 'change', 'interaction')


def pair_rows(hist, site, mask, action):
    """Match explicit history/site identities inside complete training events."""
    check(hist.shape == site.shape and hist.ndim == 1 and len(hist), 'training rows')
    lookup = {(int(h), int(s)): i for i, (h, s) in enumerate(zip(hist, site))}
    check(len(lookup) == len(hist), 'duplicate centre')
    groups = np.unique(hist//3)
    rows, mass = [], []
    for g in groups:
        members = np.arange(3*g, 3*g+3)
        check(np.isin(members, hist).all(), 'partial event')
        for field in (mask, action):
            check(np.array_equal(field[members], field[3*g:3*g+1].repeat(3, 0)),
                  'unmatched event')
        sites = np.flatnonzero(mask[3*g])
        pairs = equal_alt(action[3*g])
        check(len(sites) and pairs.shape == (16, 2), 'equal-length alternatives')
        for h, d in combinations(members, 2):
            for s in sites:
                check((h, s) in lookup and (d, s) in lookup, 'missing paired source')
                for a, b in pairs:
                    rows.append((lookup[h, s], lookup[d, s], a, b))
                    mass.append(1./(len(groups)*3*len(sites)*16))
    w = np.asarray(mass)
    check(np.isclose(w.sum(), 1.) and len(rows) == len(hist)*16, 'pair weights')
    return np.asarray(rows, dtype=np.int64), w


def contrast(x, rows, mode, opposite=None):
    """Half the sum/difference of two historical differences, with interval bounds."""
    check(mode in ('change', 'interaction'), 'contrast mode')
    i, j, a, b = rows.unbind(-1)
    other = x if opposite is None else opposite
    first = x[i, a]-other[j, a]
    if mode == 'change':
        return (first+x[i, b]-other[j, b])*.5
    return (first-other[i, b]+x[j, b])*.5


def loss(theta, x, delta, valid, target, point, plane, action, lo, hi, mass,
         rows, pair_mass, mode):
    check(mode in MODES, 'training mode')
    logp = (x @ theta).masked_fill(~valid, -torch.inf).log_softmax(-1)
    ce = -(target*logp.masked_fill(~valid, 0.)).sum(-1).mean(-1)
    offset = (logp.exp()[..., None]*delta).sum(-2)
    pred = al.mm.clearance(point[:, None], offset[:, :, None], plane, action).squeeze(-1)
    one = mass @ ce
    two = mass @ (al.c.violation(pred, lo, hi)/al.c.R).square().mean(-1)
    extra = two.new_zeros(())
    if mode == 'extra':
        extra = two
    elif mode in ('change', 'interaction'):
        q = contrast(pred, rows, mode)
        lower, upper = contrast(lo, rows, mode, hi), contrast(hi, rows, mode, lo)
        extra = pair_mass @ (al.c.violation(q, lower, upper)/al.c.R).square()
    reg = .5*al.density.REG*theta.square().sum()
    value = one+two+extra+reg
    return value, torch.stack([v.detach() for v in (value, one, two, extra, reg)])


def learn(start, args, mode):
    theta = torch.nn.Parameter(start.clone() if mode == 'joint' else torch.zeros_like(start))
    opt = torch.optim.LBFGS([theta], max_iter=al.density.ITER, line_search_fn='strong_wolfe',
                          tolerance_grad=1.e-8, tolerance_change=1.e-11)
    path = []

    def closure():
        opt.zero_grad(set_to_none=True)
        value, report = loss(theta, *args, mode)
        value.backward()
        path.append(torch.cat([report, theta.grad.norm().view(1)]).detach())
        return value

    if mode != 'joint':
        opt.step(closure)
    closure()
    trace = torch.stack(path).cpu().numpy()
    check(np.isfinite(trace).all() and torch.isfinite(theta).all()
          and trace[-1, 0] <= trace[0, 0]+1.e-10, 'invalid fit')
    return theta.detach(), trace, int(opt.state[theta].get('n_iter', 0))


def fit_fold(public, bank, targets, oldfit, oldmeta, k, fold, dev):
    mask, past, lo, hi = targets
    hist, site = np.nonzero(mask)
    ix = np.flatnonzero(fold[hist] != k)
    h, s = hist[ix], site[ix]
    tr, te = (np.flatnonzero(v) for v in (fold[:39] != k, fold[:39] == k))
    check(np.array_equal(tr, np.unique(h)), 'training fold')
    rows, pair_mass = pair_rows(h, s, mask, public['action'])
    delta, valid, geom, hy, shifted = [v[ix].to(dev) for v in bank]
    source = al.c.ray.estimate(dict(public, valid=public['z'] > 0))
    native = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)
    full = lambda v: torch.as_tensor(v, dtype=torch.float64, device=dev)
    point = native(source.point[h, s])
    target = al.density.nearest(delta, native(past[h, :, s])-point[:, None], valid)
    mass = full(1./(len(tr)*mask.sum(1)[h]))
    check(torch.allclose(mass.sum(), mass.new_tensor(1.)), 'history weights')
    common = (delta.double(), valid, target, point.double(), native(source.plane[h]).double(),
              native(source.action[h]).double(), full(lo[h, :, s]), full(hi[h, :, s]), mass,
              torch.as_tensor(rows, device=dev), full(pair_mass))
    name = f'weights_{k}.npz'
    check(digest(oldfit/name) == oldmeta['files'][name], 'weight hash')
    result, reports = dict(tr=tr, te=te, inference=np.flatnonzero(fold == k)), {}
    with np.load(oldfit/name) as old:
        for key in ('tr', 'te', 'inference'):
            check(np.array_equal(result[key], old[key]), 'old fold')
        for arm, appearance in [('geometry', torch.zeros_like(hy)), ('hy', hy), ('shifted', shifted)]:
            x = al.density.match_features(geom, delta, appearance).double()
            for mode in MODES:
                coef, trace, n = learn(full(old[arm+'_joint']), (x, *common), mode)
                if mode == 'joint':
                    check(np.allclose(trace[-1, [0, 1, 2, 4, 5]], old[arm+'_joint_trace'][-1],
                                      rtol=0., atol=1.e-7), 'M35 objective replay')
                key = arm+'_'+mode
                result[key], result[key+'_trace'] = coef.cpu().numpy(), trace
                reports[key] = dict(iterations=n, calls=len(trace), first=trace[0].tolist(),
                                    last=trace[-1].tolist(), pairs=len(rows))
                print('fit', k, key, n, trace[-1], flush=True)
            del x
    return result, reports


@torch.no_grad()
def evaluate(public, ids, folders, fold, weights, valid, dev):
    result = {a+'_'+m: np.empty((len(ids), 3, 1560, 3), np.float32)
              for a in ARMS for m in MODES}
    for i, (h, raw) in enumerate(al.c.ir.stream(ids, folders)):
        bank, obs = al.inputs(public, raw, h, dev)
        usable = bank.valid[0] & obs.visibility[0].any(-1).all(0)
        check(np.array_equal(usable.cpu().numpy(), valid[i]), 'valid grid')
        for arm in ARMS:
            x = al.features(obs, arm).double()
            for mode in MODES:
                name = arm+'_'+mode
                theta = torch.as_tensor(weights[fold[i]][name], device=dev)
                p = al.transfer.rf.normalise(x @ theta, obs.visibility[0])
                result[name][i] = (p[..., None]*obs.offset[0]).sum(-2).float().cpu().numpy()
            del x
        if i % 10 == 0:
            print('inference', i+1, flush=True)
    return result


def main(out, data, oldfit, reference, site, clock, cap, *batches):
    ids, public = al.c.ir.public_inputs(data)
    for directory, pin in ((oldfit, OLDFIT), (site, al.c.SITE), (clock, al.CLOCK)):
        check(pinned(out, directory) == pin, 'input identity')
    meta = json.loads((oldfit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(al.__file__)) and
          meta['prior'] == al.transfer.PINS['density'], 'M35 identity')
    captures = meta['captures']
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == captures, 'captures')
    with load(out, reference, al.c.ir.PINS['fit']) as ref:
        fold, valid = ref['fold'][ids], ref['valid_site'][ids]
        check(np.array_equal(ids, np.flatnonzero(ref['eligible'])) and
              np.array_equal(ids[:39], np.arange(39)), 'development population')
    with load(out, oldfit, OLDFIT) as old:
        check(np.array_equal(old['ids'], ids) and np.array_equal(old['fold'], fold), 'old panel')
        previous = {a: old[a+'_joint'] for a in ARMS}
    for directory, name in ((site, 'sites.npz'), (clock, 'material.npz')):
        check(digest(directory/name) == json.loads((directory/'done.json').read_bytes())['files'][name],
              'supervision hash')
    with np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj:
        targets = obj['mask'], obj['past'], loc['lower_m'], loc['upper_m']
        check(np.array_equal(targets[0], loc['masks_active']) and
              np.array_equal(loc['fold'], fold[:39]), 'paired supervision')
        for field in (fold[:39], loc['component'], targets[0]):
            check(np.array_equal(field, field[::3].repeat(3, 0)), 'event partition')
    for key, val in public.items():
        view = val[:39, 48] if key in ('rgb', 'z', 'pose') else val[:39]
        check(np.array_equal(view, view[::3].repeat(3, 0)), 'terminal observation '+key)
    dev = al.c.ir.tr.base.setup()
    folders = (cap, *batches)
    bank = al.observed_set(public, folders, targets[0], dev)
    x = {k: v[:39] for k, v in public.items()}
    weights, reports, files = {}, {}, {}
    for k in range(4):
        weights[k], reports[k] = fit_fold(x, bank, targets, oldfit, meta, k, fold, dev)
        name = f'weights_{k}.npz'
        files[name] = save(out, name, **weights[k])
    del bank
    pred = evaluate(public, ids, folders, fold, weights, valid, dev)
    replay = {a: float(np.abs(pred[a+'_joint']-previous[a]).max()) for a in ARMS}
    check(all(np.isfinite(v).all() for v in pred.values()) and max(replay.values()) <= 1.e-6,
          'M35 prediction replay')
    files['cases.npz'] = save(out, 'cases.npz', ids=ids, fold=fold, **pred)
    seal(out, files=files, script=digest(Path(__file__)), oldfit=OLDFIT,
         fit=al.c.ir.PINS['fit'], prior=al.transfer.PINS['density'], site=al.c.SITE,
         clock=al.CLOCK, captures=captures, fits=reports, replay=replay,
         ridge=al.density.REG, steps=al.density.ITER, max_allocated=torch.cuda.max_memory_allocated(),
         scope='F3 training folds only. Trace: total, correspondence, absolute, added, regularizer, '
               'gradient. Point correspondence shared across actions. Pair sums and differences '
               'use equal-length alternatives with equal coefficients and intervals.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
