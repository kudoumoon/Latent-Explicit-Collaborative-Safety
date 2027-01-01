"""M48. OUT DATA M35FIT TRANSFER SITE CLOCK CAP B1 B2 B9 B10.

Train the M35 point correspondence with an auxiliary three-dimensional
material displacement loss. Each F3 history has one labelled moving part
(including its stationary cases). The pinned material_targets._history
selects a scalar active_id and applies one link_world transform per stamp
to all its current valid centres. This grouping is training supervision.
Prediction uses no masks, component IDs, centroids or motion labels.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import aligned_consequence as al
from .action_contrast import OLDFIT
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

ARMS = al.ARMS
MODES = ('joint', 'relative', 'absolute', 'centroid')
OPT = dict(max_iter=al.density.ITER, max_eval=5*al.density.ITER//4,
           line_search_fn='strong_wolfe', tolerance_grad=1.e-8, tolerance_change=1.e-11)


def validate_groups(mask, component, fold):
    """Complete F3 events and unsplit connected components in the original folds."""
    n = len(mask)
    check(n > 0 and n % 3 == 0 and mask.ndim == 2 and mask.dtype == bool
          and mask.any(1).all() and component.shape == fold.shape == (n,), 'F3 groups')
    for field in (fold, component, mask):
        check(np.array_equal(field, field[::3].repeat(3, 0)), 'event partition')
    for group in np.unique(component):
        check(len(np.unique(fold[component == group])) == 1, 'component crosses folds')


def material_terms(error, sizes):
    """Per-history and per-stamp mean squared Euclidean errors in radius units.

    Rows are contiguous by history. For e_i = (predicted - true offset) / R,
    mean ||e_i||² = mean ||e_i - mean e||² + ||mean e||² at each stamp.
    Relative equals sum_ij ||e_i - e_j||² / (2 n²) without forming pairs.
    A singleton contributes zero relative error and retains its history weight.
    """
    check(error.ndim == 3 and error.shape[1:] == (3, 3) and len(sizes)
          and min(sizes) > 0 and sum(sizes) == len(error), 'material groups')
    pieces = (error/al.c.R).split(sizes)
    means = torch.stack([part.mean(0) for part in pieces])
    relative = torch.stack([(part-centre).square().sum(-1).mean()
                            for part, centre in zip(pieces, means.unbind(), strict=True)]).mean()
    absolute = torch.stack([part.square().sum(-1).mean() for part in pieces]).mean()
    centroid = means.square().sum(-1).mean()
    return dict(relative=relative, absolute=absolute, centroid=centroid)


def loss(theta, x, delta, valid, target, point, plane, action, lo, hi, mass,
         reference, sizes, mode):
    check(mode in MODES, 'training mode')
    logp = (x @ theta).masked_fill(~valid, -torch.inf).log_softmax(-1)
    ce = -(target*logp.masked_fill(~valid, 0.)).sum(-1).mean(-1)
    offset = (logp.exp()[..., None]*delta).sum(-2)
    pred = al.mm.clearance(point[:, None], offset[:, :, None], plane, action).squeeze(-1)
    one = mass @ ce
    two = mass @ (al.c.violation(pred, lo, hi)/al.c.R).square().mean(-1)
    extra = two.new_zeros(())
    if mode != 'joint':
        extra = material_terms(offset-reference, sizes)[mode]
    reg = .5*al.density.REG*theta.square().sum()
    value = one+two+extra+reg
    return value, torch.stack([v.detach() for v in (value, one, two, extra, reg)])


def learn(start, args, mode):
    theta = torch.nn.Parameter(start.clone() if mode == 'joint' else torch.zeros_like(start))
    opt = torch.optim.LBFGS([theta], **OPT)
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
    sizes = tuple(int(n) for n in mask[tr].sum(1))
    check(np.array_equal(h, np.repeat(tr, sizes)), 'centre order')
    delta, valid, geom, hy, shifted = [v[ix].to(dev) for v in bank]
    source = al.c.ray.estimate(dict(public, valid=public['z'] > 0))
    native = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)
    full = lambda v: torch.as_tensor(v, dtype=torch.float64, device=dev)
    point = native(source.point[h, s])
    reference = native(past[h, :, s])-point[:, None]
    target = al.density.nearest(delta, reference, valid)
    mass = full(1./(len(tr)*mask.sum(1)[h]))
    check(torch.allclose(mass.sum(), mass.new_tensor(1.)), 'history weights')
    common = (delta.double(), valid, target, point.double(), native(source.plane[h]).double(),
              native(source.action[h]).double(), full(lo[h, :, s]), full(hi[h, :, s]), mass,
              reference.double(), sizes)
    name = f'weights_{k}.npz'
    check(digest(oldfit/name) == oldmeta['files'][name], 'weight hash')
    result, reports = dict(tr=tr, te=te, inference=np.flatnonzero(fold == k)), {}
    with np.load(oldfit/name) as old:
        for key in ('tr', 'te', 'inference'):
            check(np.array_equal(result[key], old[key]), 'old fold')
        for arm, appearance in [('geometry', torch.zeros_like(hy)), ('hy', hy), ('shifted', shifted)]:
            x = al.density.match_features(geom, delta, appearance).double()
            check(x.shape[-1] == 17 and old[arm+'_joint'].shape == (17,), 'M35 features')
            for mode in MODES:
                coef, trace, n = learn(full(old[arm+'_joint']), (x, *common), mode)
                if mode == 'joint':
                    check(np.allclose(trace[-1, [0, 1, 2, 4, 5]], old[arm+'_joint_trace'][-1],
                                      rtol=0., atol=1.e-7), 'M35 objective replay')
                key = arm+'_'+mode
                result[key], result[key+'_trace'] = coef.cpu().numpy(), trace
                reports[key] = dict(iterations=n, calls=len(trace), first=trace[0].tolist(),
                                    last=trace[-1].tolist(), histories=len(sizes), sites=len(h),
                                    iteration_limit=n >= OPT['max_iter'],
                                    evaluation_limit=len(trace)-1 >= OPT['max_eval'])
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
    check(len(batches) == 4, 'expected B1 B2 B9 B10')
    ids, public = al.c.ir.public_inputs(data)
    for directory, pin in ((oldfit, OLDFIT), (site, al.c.SITE), (clock, al.CLOCK)):
        check(pinned(out, directory) == pin, 'input identity')
    meta = json.loads((oldfit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(al.__file__)) and
          meta['prior'] == al.transfer.PINS['density'] and meta['fit'] == al.c.ir.PINS['fit']
          and meta['clock'] == al.CLOCK and meta['site'] == al.c.SITE, 'M35 identity')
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
    producer = Path(__file__).with_name('material_targets.py')
    check(digest(producer) == json.loads((clock/'done.json').read_bytes())['scripts'][producer.name],
          'material identity producer')
    with np.load(site/'sites.npz') as loc, np.load(clock/'material.npz') as obj:
        targets = obj['mask'], obj['past'], loc['lower_m'], loc['upper_m']
        check(np.array_equal(targets[0], loc['masks_active']) and
              np.array_equal(loc['fold'], fold[:39]), 'paired supervision')
        validate_groups(targets[0], loc['component'], fold[:39])
        check(len(ids) == 162 and targets[0].shape == (39, 1560) and targets[0].sum() == 4065
              and len(np.unique(loc['component'])) == 11 and set(fold[:39]) == set(range(4)),
              'F3 coverage')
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
         optimizer=OPT, arms=ARMS, modes=MODES, radius_m=al.c.R, auxiliary_weight=1.,
         scope='F3 training folds only. Trace: total, correspondence, clearance, auxiliary, '
               'regularizer, gradient L2. Joint replays M35. Auxiliary averages squared '
               '3D errors over sites within history, then stamps and histories equally. '
               'Absolute equals relative plus centroid at identical parameters. '
               'Calls include final closure. Budget flags do not certify convergence.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
