"""M43. OUT DATA M35FIT TRANSFER SITE CLOCK CAP B1 B2 B9 B10.

Keep the marginal hypotheses fixed. Only learn which unobserved trajectories
they might jointly describe. No action labels are used to fit the transitions.
"""
import json
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import torch

from . import action_contrast as ac, aligned_consequence as al
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

ARMS = al.ARMS
MODES = ('mean', 'independent', 'rank', 'velocity', 'average', 'learned')
PERM = np.array(list(permutations(range(4))))
MATRICES = np.eye(4)[PERM].reshape(24, 16)
# Paths indexed in chronological order (24,36,42), independent assignments.
PATHS = np.stack([np.arange(4)*16+p*4+q[p] for p in PERM for q in PERM])


def bins(delta, prob):
    """Split all equal-depth observations proportionally, including boundary atoms."""
    check(delta.shape[:-1] == prob.shape and delta.shape[-1] == 3
          and np.isfinite(delta).all() and np.isfinite(prob).all()
          and (prob >= 0).all() and np.allclose(prob.sum(-1), 1., atol=1.e-10, rtol=0.),
          'marginal support')
    shape = prob.shape[:-1]
    p = prob.reshape(-1, prob.shape[-1])
    d = delta.reshape(*p.shape, 3)
    idx = np.argsort(d[..., 2], kind='stable')
    d = np.take_along_axis(d, idx[..., None], axis=1)
    p = np.take_along_axis(p, idx, axis=1)
    # Same depth anywhere inside a CDF boundary is treated as a single atom.
    cdf = np.cumsum(p, axis=1)
    cum = np.cumsum(d*p[..., None], axis=1)
    parts = [np.zeros_like(cum[:, 0])]
    j = np.arange(len(p))
    for q in (.25, .5, .75):
        threshold = d[j, (cdf >= q).argmax(1), 2]
        low = (d[..., 2] < threshold[:, None]).sum(1)
        top = (d[..., 2] <= threshold[:, None]).sum(1)-1
        before = np.where(low > 0, cdf[j, low-1], 0.)
        begin = np.where(low[:, None] > 0, cum[j, low-1], 0.)
        mass = cdf[j, top]-before
        check((mass > 0).all(), 'zero boundary mass')
        fraction = (q-before)/mass
        parts.append(begin+fraction[:, None]*(cum[j, top]-begin))
    parts.append(cum[:, -1])
    return (4*np.diff(np.stack(parts, 1), axis=1)).reshape(*shape, 4, 3)


def design(nodes):
    """[n,3,4,3] relative positions -> [n,2,24,5] permutation costs."""
    v = nodes/nodes.new_tensor([1., .5, .25])[None, :, None, None]
    a, b = v[:, :-1, :, None], v[:, 1:, None, :]
    delta = (a-b)/al.c.R
    speed = delta.norm(dim=-1)
    cost = torch.cat([speed[..., None], speed.asinh()[..., None], delta.abs().asinh()], -1)
    flat = cost.flatten(2, 3)
    return (nodes.new_tensor(MATRICES) @ flat)/4.


def transition(x, theta):
    mix = (x @ theta).softmax(-1)
    return (mix @ x.new_tensor(MATRICES)).unflatten(-1, (4, 4))


def teacher(nodes, truth):
    error = (nodes-truth[:, :, None]).square().sum(-1)
    tied = error <= error.amin(-1, keepdim=True)+1.e-14
    weights = tied.double()/tied.sum(-1, keepdim=True)
    return weights[:, :-1, :, None]*weights[:, 1:, None, :]


def train(nodes, truth, hist):
    counts = np.bincount(hist)
    mass = nodes.new_tensor(1./(len(np.unique(hist))*counts[hist]))
    check(abs(mass.sum().item()-1.) < 1.e-12, 'history weight')
    x = design(nodes)
    y = teacher(nodes, truth)
    theta = torch.nn.Parameter(x.new_zeros(x.shape[-1]))
    opt = torch.optim.LBFGS([theta], max_iter=64, line_search_fn='strong_wolfe',
                            tolerance_grad=1.e-8, tolerance_change=1.e-11)
    trace = []
    # Use logsumexp over the six permutations containing each edge.
    edge = torch.as_tensor(np.stack([np.where(m)[0] for m in MATRICES.T]), device=x.device)

    def closure():
        opt.zero_grad(set_to_none=True)
        logits = (x @ theta).log_softmax(-1)
        logprob = logits[..., edge].logsumexp(-1)
        ce = mass @ (-(y.flatten(-2)*logprob).sum(-1).mean(-1))
        value = ce+.0005*theta.square().sum()
        value.backward()
        trace.append([value.item(), ce.item(), theta.grad.norm().item()])
        return value

    opt.step(closure)
    closure()
    trace = np.asarray(trace)
    check(np.isfinite(trace).all() and torch.isfinite(theta).all() and
          trace[-1, 0] <= trace[0, 0]+1.e-10, 'nonfinite or failed coupling fit')
    coef = theta.detach()
    average = (mass[:, None, None, None]*transition(x, coef)).sum(0)
    return coef, average, dict(trace=trace.tolist(), theta=coef.tolist(),
                               average=average.tolist(), iterations=opt.state[theta]['n_iter'])


def matrices(x, coef, average):
    cost = x[..., 0]
    best = cost <= cost.amin(-1, keepdim=True)+1.e-12
    weights = best.to(x)/best.sum(-1, keepdim=True)
    velocity = (weights @ x.new_tensor(MATRICES)).unflatten(-1, (4, 4))
    rank = torch.eye(4, dtype=x.dtype, device=x.device).expand_as(velocity)
    yield 'independent', torch.full_like(rank, .25)
    yield 'rank', rank
    yield 'velocity', velocity
    yield 'average', average.expand_as(velocity)
    yield 'learned', transition(x, coef)


def possible(bits):
    """Every two-step doubly stochastic Markov law is a mixture of 576 pairs."""
    z = bits.reshape(-1, 64)
    low, high = z.all(-1), z.any(-1)
    partial = torch.where(low != high)[0]
    index = torch.as_tensor(PATHS, device=bits.device)
    for j in partial.split(1024):
        values = z[j][:, index].sum(-1)
        low[j], high[j] = values.amin(1) > 2, values.amax(1) > 2
    return low.reshape(bits.shape[:-1]), high.reshape(bits.shape[:-1])


def trajectory_hits(point, nodes, plane, action):
    """Sweep unique edges once. Return [actions,sites,64] booleans."""
    projected = (nodes.flatten(0, 2) @ plane).reshape_as(nodes)
    height = nodes-projected
    base = point @ plane
    first = base[:, None].expand(-1, 4, -1)
    late = (point-base)[:, None].expand(-1, 4, -1)
    masks = []
    for k, (a, b) in enumerate(zip(al.mm.TIMES, al.mm.TIMES[1:])):
        end = base[:, None]-projected[:, 2-k]
        z_end = (point-base)[:, None]-height[:, 2-k]
        x = first[None, :, :, None]-a*action[:, None, None, None]
        y = end[None, :, None]-b*action[:, None, None, None]
        z = late[None, :, :, None]
        w = z_end[None, :, None]-z
        gap = al.mm._closest(x, y-x, z, w).sqrt()-al.mm.RADIUS
        masks.append(gap < -.001)
        first, late = end, z_end
    # The sweep runs in reverse time. Each final path is indexed early, middle, late.
    h = masks[0][:, :, 0, None, None, :] | masks[1].transpose(-1, -2)[:, :, None]
    return (h | masks[2].transpose(-1, -2)[..., None]).flatten(2)


def hit_mass(paths, t):
    check((t >= 0).all() and (t.sum(-1)-1).abs().max() < 1.e-11 and
          (t.sum(-2)-1).abs().max() < 1.e-11, 'doubly stochastic')
    p = (t[:, 0, :, :, None]*t[:, 1, None, :, :]*.25).flatten(1)
    prob = (paths*p[None]).sum(-1)
    check(torch.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1.+1.e-12,
          'invalid path mass')
    half = (prob-.5).abs() < 1.e-12
    return torch.where(half, .5, prob.clamp_max(1.)), int((half & (prob != .5)).sum())


def weights(oldfit, meta, fold):
    result = {}
    for k in range(4):
        name = f'weights_{k}.npz'
        check(digest(oldfit/name) == meta['files'][name], 'parameter hash')
        with np.load(oldfit/name) as w:
            for key, group in [('tr', fold[:39] != k), ('te', fold[:39] == k),
                               ('inference', fold == k)]:
                check(np.array_equal(w[key], np.flatnonzero(group)), 'fold membership')
            for arm in ARMS:
                result[arm, k] = w[arm+'_joint']
    return result


@torch.no_grad()
def extract(ids, public, folders, params, previous, fold, valid, active, dev):
    check(not (active & ~valid[:39]).any(), 'active sites without support')
    hist, sites = np.nonzero(active)
    train_bank = {p: np.full((len(hist), 3, 4, 3), np.nan) for p in params}
    pred = {arm: np.zeros((*valid.shape, 3, 4, 3)) for arm in ARMS}
    replay = {arm: [0., 0.] for arm in ARMS}
    seen = []
    for i, (h, raw) in enumerate(al.c.ir.stream(ids, folders)):
        check(ids[i] == h, 'stream order')
        seen.append(h)
        bank, obs = al.inputs(public, raw, h, dev)
        mask = obs.visibility[0]
        v = valid[i]
        check(np.array_equal((bank.valid[0] & mask.any(-1).all(0)).cpu().numpy(), v),
              'support mismatch')
        offset = obs.offset[0].transpose(0, 1).cpu().numpy()
        for arm in ARMS:
            x = al.features(obs, arm).double()
            theta = torch.as_tensor(params[arm, fold[i]], device=dev)
            p = al.transfer.rf.normalise(x @ theta, mask)
            avg = (p[..., None]*obs.offset[0]).sum(-2).float().cpu().numpy()
            r = replay[arm]
            r[0] = max(r[0], float(np.abs(avg-previous[arm][i]).max()))
            if v.any():
                b = bins(offset[v], p.transpose(0, 1).cpu().numpy()[v])
                pred[arm][i, v] = b
                r[1] = max(r[1], float(np.abs(b.mean(-2).transpose(1, 0, 2)
                                               -avg[:, v]).max()))
            if i < 39:
                use = hist == i
                s = sites[use]
                xi, mi = x[:, s], mask[:, s]
                for k in range(4):
                    if k == fold[i]:
                        continue
                    theta = torch.as_tensor(params[arm, k], device=dev)
                    prob = al.transfer.rf.normalise(xi @ theta, mi)
                    train_bank[arm, k][use] = bins(offset[s], prob.transpose(0, 1).cpu().numpy())
            del x
        if i % 10 == 0:
            print('marginals', i+1, replay, flush=True)
    check(np.array_equal(seen, ids) and np.isfinite(list(replay.values())).all()
          and np.max(list(replay.values())) <= 1.e-6, 'M35 marginal replay')
    return train_bank, pred, replay


def fit_all(train_bank, point, fold, active, past):
    hist, sites = np.nonzero(active)
    registry, reports = {}, {}
    for (arm, k), bank in train_bank.items():
        use = fold[hist] != k
        h, s = hist[use], sites[use]
        check(np.isfinite(bank[use]).all() and np.isnan(bank[~use]).all()
              and np.array_equal(np.unique(h), np.flatnonzero(fold[:39] != k)),
              'non-training nodes or missing fold')
        target = past[h, :, s].astype(np.float64)-point[h, s, None]
        coef, mean, info = train(torch.from_numpy(bank[use]), torch.from_numpy(target), h)
        reports[f'{arm}_{k}'] = dict(info, sites=len(h), histories=np.unique(h).tolist())
        registry[arm, k] = coef, mean
        print('fit', arm, k, info['trace'][-1], flush=True)
    return registry, reports


@torch.no_grad()
def evaluate(source, fold, valid, pred, previous, registry, dev):
    from .aligned_score import sweep

    shape = len(valid), 34, valid.shape[1]
    result, diagnostics = {}, {}
    full = lambda x: torch.as_tensor(x, dtype=torch.double, device=dev)
    for arm in ARMS:
        gap = sweep(source.point, source.plane, source.action, previous[arm])
        check(np.isfinite(gap).all(), 'nonfinite mean')
        result[arm+'_mean'] = ((gap < -.001) & valid[:, None]).astype(np.float64)
        for mode in (*MODES[1:], 'min', 'max'):
            result[arm+'_'+mode] = np.zeros(shape, bool if mode in ('min', 'max') else float)
        stats = {mode: dict(half=0, adjusted=0) for mode in MODES[1:]}
        for i, v in enumerate(valid):
            if not v.any():
                continue
            nodes = full(pred[arm][i, v])
            paths = trajectory_hits(full(source.point[i, v]), nodes, full(source.plane[i]),
                                    full(source.action[i]))
            low, high = possible(paths)
            result[arm+'_min'][i][:, v] = low.cpu().numpy()
            result[arm+'_max'][i][:, v] = high.cpu().numpy()
            coef, avg = registry[arm, fold[i]]
            for mode, t in matrices(design(nodes), coef.to(dev), avg.to(dev)):
                prob, adjust = hit_mass(paths, t)
                check(((low <= (prob > .5)) & ((prob > .5) <= high)).all(), 'path bound')
                result[arm+'_'+mode][i][:, v] = prob.cpu().numpy()
                stats[mode]['half'] += int((prob == .5).sum())
                stats[mode]['adjusted'] += adjust
            if i % 25 == 0:
                print('sweep', arm, i+1, flush=True)
        collapsed = (np.ptp(pred[arm][valid], axis=2) <= 1.e-12).all(-1)
        diagnostics[arm] = dict(stats=stats, collapsed_by_time=collapsed.sum(0).tolist(),
                                collapsed_all=int(collapsed.all(-1).sum()), sites=int(valid.sum()))
    return result, diagnostics


def main(out, data, oldfit, reference, site, clock, cap, *batches):
    ids, public = al.c.ir.public_inputs(data)
    for directory, pin in ((oldfit, ac.OLDFIT), (site, al.c.SITE), (clock, al.CLOCK)):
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
    with load(out, oldfit, ac.OLDFIT) as old:
        check(np.array_equal(old['ids'], ids) and np.array_equal(old['fold'], fold), 'old panel')
        previous = {a: old[a+'_joint'] for a in ARMS}
    for directory, name in ((site, 'sites.npz'), (clock, 'material.npz')):
        check(digest(directory/name) == json.loads((directory/'done.json').read_bytes())['files'][name],
              'supervision hash')
    with np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj:
        targets = obj['mask'], obj['past']
        check(np.array_equal(targets[0], loc['masks_active']) and
              np.array_equal(loc['fold'], fold[:39]), 'paired supervision')
        for field in (fold[:39], loc['component'], targets[0]):
            check(np.array_equal(field, field[::3].repeat(3, 0)), 'event partition')
    for key, val in public.items():
        view = val[:39, 48] if key in ('rgb', 'z', 'pose') else val[:39]
        check(np.array_equal(view, view[::3].repeat(3, 0)), 'terminal observation '+key)
    dev = al.c.ir.tr.base.setup()
    inputs = {k: v[ids] for k, v in public.items()}
    source = al.c.ray.estimate(dict(inputs, valid=inputs['z'] > 0))
    check(not (valid & ~source.valid).any(), 'public support')
    params = weights(oldfit, meta, fold)
    bank, pred, replay = extract(ids, public, (cap, *batches), params, previous,
                                 fold, valid, targets[0], dev)
    registry, reports = fit_all(bank, source.point, fold, *targets)
    result, diagnostics = evaluate(source, fold, valid, pred, previous, registry, dev)
    files = {'nodes.npz': save(out, 'nodes.npz', ids=ids, fold=fold, valid=valid, **pred),
             'cases.npz': save(out, 'cases.npz', ids=ids, fold=fold, valid=valid, **result)}
    seal(out, files=files, script=digest(Path(__file__)), oldfit=ac.OLDFIT,
         fit=al.c.ir.PINS['fit'], prior=al.transfer.PINS['density'], site=al.c.SITE,
         clock=al.CLOCK, captures=captures, fits=reports, replay=replay,
         max_allocated=torch.cuda.max_memory_allocated(), diagnostics=diagnostics,
         scope='Development only. Four equal-mass nodes per time. Half within 1e-12 '
               'is a tie. Collapse tolerance 1e-12 m. Bounds are pointwise per action.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
