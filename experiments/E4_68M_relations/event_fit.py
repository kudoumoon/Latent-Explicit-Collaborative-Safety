"""M30. OUT OBS OWNER PANEL. First-event distribution, no M23 output used."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
import torch

from . import event_read as read, leverage as lev
from .leverage import check, digest, seal, pinned

ARMS = dict(movement=(), geometry=('geom',), rgbd=('geom', 'rgbd'),
            hy=('geom', 'local'), shifted=('geom', 'shifted'),
            wrong_time=('geom', 'wrong_time'), current=('geom', 'current'),
            global_hy=('geom', 'scene'))
EDITS = dict(edit_time='wrong_time', edit_space='shifted')
SOLVER = dict(maxiter=600, maxls=50, ftol=1.e-12, gtol=1.e-6, maxcor=20)


def targets(owners, train):
    source = owners['first_penetration'][train]
    t = owners['first_penetration_s'][train]
    active = source == 'active'
    fixed = source == 'static'
    y = owners['y'][train]
    check(np.array_equal(y, active | fixed) and (source[~y] == 'none').all()
          and np.isnan(t[~y]).all() and np.isfinite(t[y]).all()
          and ((0 <= t[y]) & (t[y] <= 1)).all()
          and (t[y][:, 1] >= t[y][:, 0]).all(), 'censored labels')
    bands = (t[..., :1] <= read.ENDS) & ((t[..., 1:] > read.STARTS) | (read.STARTS == 0.))
    valid = np.concatenate([~y[..., None], fixed[..., None] & bands, active[..., None] & bands], -1)
    check(valid.any(-1).all(), 'missing category')
    return valid.reshape(-1, 7)


def movement(actions):
    a = actions.astype(float)
    x = np.concatenate([a, np.linalg.norm(a, axis=-1, keepdims=True)], axis=-1)
    parts = x[..., None, :]*read.ENDS[:, None]
    return np.concatenate([np.broadcast_to(x[..., None, :], parts.shape), parts], axis=-1)


def stats(x):
    mu = x.mean(0)
    rms = ((x-mu).square().sum()/len(x)).sqrt()
    check(rms.isfinite() and rms > 0, 'empty input block')
    return mu, rms


def scores(x, v):
    # Separate weights by physical cause. Shared across movement intervals.
    raw = (x @ v[6:].view(-1, 2)).view(-1, 3, 2).transpose(1, 2).reshape(-1, 6)+v[:6]
    return torch.cat([torch.zeros_like(raw[:, :1]), raw], 1)


def objective(par, x, valid):
    v = torch.as_tensor(par, dtype=x.dtype, device=x.device)
    logits = scores(x, v)
    selected = logits.masked_fill(~valid, -torch.inf)
    # Gradient of -log(sum_i in S p_i), with the restricted softmax as the target.
    delta = (logits.softmax(-1)-selected.softmax(-1))[:, 1:]
    loss = (logits.logsumexp(-1)-selected.logsumexp(-1)).sum()+.5*torch.dot(v, v)
    d = delta.view(-1, 2, 3).transpose(1, 2).reshape(-1, 2)
    grad = torch.cat([delta.sum(0), (x.T @ d).flatten()])+v
    return loss.item(), grad.cpu().numpy()


def fit(x, mask):
    valid = torch.as_tensor(mask, device=x.device)
    check(x.dtype == torch.float64 and x.shape[0] == len(mask)*3
          and mask.shape[1] == 7 and mask.dtype == bool and mask.any(1).all(), 'training layout')
    init = np.zeros(6+2*x.shape[1])
    opt = minimize(objective, init, jac=True, args=(x, valid), method='L-BFGS-B', options=SOLVER)
    check(np.isfinite(opt.x).all() and np.isfinite(opt.fun) and np.isfinite(opt.jac).all(),
          'nonfinite solution')
    info = dict(loss=float(opt.fun), steps=int(opt.nit), evaluations=int(opt.nfev),
                max_gradient=float(np.abs(opt.jac).max()), success=bool(opt.success),
                reason=str(opt.message), support=mask.sum(0).tolist(),
                ambiguous=int((mask.sum(1) > 1).sum()))
    return opt.x, info


def vector(x, ids, dev):
    part = x[ids]
    if part.ndim == 3:
        part = np.repeat(part[:, None], 34, axis=1)
    check(part.shape[:3] == (len(ids), 34, 3), 'segment conditioning')
    return torch.as_tensor(part.reshape(-1, part.shape[-1]), device=dev, dtype=torch.float64)


def prepare(values, names, ix, dev):
    norms = []
    chunks = []
    for key in names:
        x = vector(values[key], ix, dev)
        mu, scale = stats(x)
        norms.append((mu, scale))
        chunks.append(x.sub_(mu).div_(scale))
    return torch.cat(chunks, 1), norms


def predict(values, names, ix, dev, norms, weights):
    cols = []
    for key, (mu, scale) in zip(names, norms, strict=True):
        x = vector(values[key], ix, dev)
        cols.append(x.sub_(mu).div_(scale))
    params = torch.as_tensor(weights, device=dev)
    raw = scores(torch.cat(cols, 1), params)
    return raw.cpu().numpy().reshape(len(ix), 34, 7)


def assemble(out, observations, owner, panel):
    receipt = pinned(out, observations)
    meta = json.loads((observations/'done.json').read_bytes())
    check(meta['script'] == digest(Path(read.__file__)) and meta['data'] == read.ir.tr.wide.DATA
          and meta['times'] == read.HISTORY and meta['observations'] == 162, 'feature identity')
    values = {}
    for file, expected in meta['files'].items():
        check(digest(observations/file) == expected, 'feature content')
        values[Path(file).stem] = np.load(observations/file, mmap_mode='r')
    ids = values['ids']
    with lev.load(out, owner, lev.OWNER) as y, lev.load(out, panel, lev.fs.PINS['panel']) as p:
        fold = y['fold']
        component = y['component']
        group = p['group'][ids]
        check(np.array_equal(ids, y['ids']) and np.array_equal(fold, p['fold'][ids])
              and np.array_equal(component, p['component'][ids])
              and np.array_equal(ids, np.flatnonzero(p['eligible']))
              and set(fold) == set(range(4)), 'development rows')
        for grouping, n in [(component, 32), (group, 50)]:
            check(len(set(grouping)) == n and all(len(set(fold[grouping == k])) == 1
                  for k in set(grouping)), 'group isolation')
        masks = {k: targets(y, fold != k) for k in range(4)}
    check(values['action'].shape == (162, 34, 3), 'movement input')
    values['movement'] = movement(values['action'])
    return receipt, values, masks, fold, group


def main(out, observations, owner, panel):
    dev = read.ir.tr.base.setup()
    receipt, values, masks, fold, group = assemble(out, observations, owner, panel)
    methods = [*ARMS, *EDITS]
    outputs = {k: np.full((162, 34, 7), np.nan) for k in methods}
    files, records = {}, {}
    for k in range(4):
        tr = np.flatnonzero(fold != k)
        te = np.flatnonzero(fold == k)
        params = dict(train=tr, test=te)
        for arm, channels in ARMS.items():
            names = ('movement', *channels)
            design, norms = prepare(values, names, tr, dev)
            solution, state = fit(design, masks[k])
            del design
            params[arm+'_theta'] = solution
            for key, (mu, scale) in zip(names, norms, strict=True):
                params[arm+'_'+key+'_mean'] = mu.cpu().numpy()
                params[arm+'_'+key+'_scale'] = scale.item()
            outputs[arm][te] = predict(values, names, te, dev, norms, solution)
            if arm == 'hy':
                for edit, feature in EDITS.items():
                    outputs[edit][te] = predict(values, (*names[:-1], feature), te,
                                                dev, norms, solution)
            print(k, arm, state['steps'], state['loss'], state['success'], flush=True)
            records[f'{arm}_{k}'] = state
        name = f'weights_{k}.npz'
        files[name] = read.ir.tr.signature_targets.save(out, name, **params)
    check(all(np.isfinite(v).all() and (v[..., 0] == 0).all() for v in outputs.values()),
          'incomplete predictions')
    cases = {k: softmax(v, axis=-1) for k, v in outputs.items()}
    files['cases.npz'] = read.ir.tr.signature_targets.save(
        out, 'cases.npz', ids=values['ids'], group=group, action=values['action'],
        fold=fold, **cases, **{k+'_raw': v for k, v in outputs.items()})
    seal(out, files=files, records=records, script=digest(Path(__file__)), features=receipt,
         owner=lev.OWNER, panel=lev.fs.PINS['panel'], methods=methods, blocks=ARMS,
         substitutions=EDITS, solver=SOLVER, max_allocated=torch.cuda.max_memory_allocated(),
         converged=all(v['success'] for v in records.values()),
         scope='Train-only asset-component folds. Source type and first interval, not identity.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
