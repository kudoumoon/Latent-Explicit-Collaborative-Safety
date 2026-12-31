"""M31. OUT FEATURES OWNER PANEL BASE. Re-factor the same first-event target."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
import torch

from . import event_fit as fit
from .leverage import check, digest, seal, pinned, load

FEATURES = '244527c0f6447f37941f023b527c8eb945723aa241e8ee76ec317b7ae9a95487'
BASE = '93c0443e742d5d092f74ea946e0914144ef66f2642e9b194d3f76dde55ecd295'
ORDERS = ('joint', 'fixed', 'active')
# For joint, gg and hh are bitwise reused frozen controls.
ROUTES = dict(gg=('geometry', None), hh=('hy', None), gh=('hy', 1), hg=('hy', 0),
              gs=('shifted', 1), gt=('wrong_time', 1), gr=('rgbd', 1), gc=('current', 1))


def combine(logits, order):
    """Return log odds relative to no event. Each block has shape (n,3)."""
    check(order in ORDERS, 'factor order')
    if order == 'joint':
        return logits
    null, fixed, active = logits[:, :1], logits[:, 1:4], logits[:, 4:]
    if order == 'fixed':
        normal = torch.cat((null, active), 1).logsumexp(1, keepdim=True)
        return torch.cat((null, fixed+normal, active), 1)
    normal = torch.cat((null, fixed), 1).logsumexp(1, keepdim=True)
    return torch.cat((null, fixed, active+normal), 1)


def objective(theta, x, valid, order, keep):
    v = torch.as_tensor(theta, device=x.device, dtype=x.dtype).requires_grad_()
    logits = combine(fit.scores(x, v*keep), order)
    observed = logits.masked_fill(~valid, -torch.inf)
    nll = (logits.logsumexp(-1)-observed.logsumexp(-1)).sum()
    loss = nll+.5*torch.dot(v, v)
    gradient, = torch.autograd.grad(loss, v)
    return loss.item(), gradient.detach().cpu().numpy()


def routing(width, common, owner):
    keep = np.ones((width, 2))
    if owner is not None:
        check(owner in (0, 1) and common < width, 'missing conditional features')
        keep[common:, 1-owner] = 0.
    return np.r_[np.ones(6), keep.ravel()]


def estimate(design, mask, order, common, owner):
    flags = routing(design.size(1), common, owner)
    valid = torch.as_tensor(mask, device=design.device)
    keep = torch.as_tensor(flags, device=design.device)
    result = minimize(objective, np.zeros_like(flags), jac=True, method='L-BFGS-B',
                      args=(design, valid, order, keep), options=fit.SOLVER)
    check(np.isfinite(result.fun) and np.isfinite(result.x).all()
          and np.isfinite(result.jac).all() and (result.x[flags == 0] == 0).all(), 'solution')
    return result.x, dict(loss=float(result.fun), steps=int(result.nit),
                          max_gradient=float(np.abs(result.jac).max()), success=bool(result.success),
                          reason=str(result.message), parameters=int(flags.sum()))


def combined(raw, order):
    data = torch.tensor(raw.reshape(-1, 7), dtype=torch.float64)
    return softmax(combine(data, order).numpy().reshape(raw.shape), axis=-1)


def run(out, values, masks, fold, group, base, dev):
    methods = [order+'_'+route for order in ORDERS for route in ROUTES]
    all_raw = {k: np.full((162, 34, 7), np.nan) for k in methods}
    records, files = {}, {}
    for route, channel in [('gg', 'geometry'), ('hh', 'hy')]:
        mode = 'joint_'+route
        all_raw[mode] = base[channel+'_raw']
        check(np.array_equal(combined(all_raw[mode], 'joint'), base[channel]), 'M30 base')
    for k in range(4):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        weights = dict(train=tr, test=te)
        for channel in dict.fromkeys(v[0] for v in ROUTES.values()):
            names = ('movement', *fit.ARMS[channel])
            design, norms = fit.prepare(values, names, tr, dev)
            common = sum(len(x[0]) for x in norms[:2])
            for name, (mu, rms) in zip(names, norms, strict=True):
                weights[name+'_mean'] = mu.cpu().numpy()
                weights[name+'_scale'] = rms.item()
            trained = {}
            for route, (arm, owner) in ROUTES.items():
                if channel != arm:
                    continue
                for order in ORDERS:
                    key = order+'_'+route
                    if key in ('joint_hh', 'joint_gg'):
                        continue
                    theta, state = estimate(design, masks[k], order, common, owner)
                    records[key+'_'+str(k)] = state
                    weights[key+'_theta'] = theta
                    trained[key] = theta
                    print(k, key, state['steps'], state['success'], flush=True)
            del design
            for key, theta in trained.items():
                all_raw[key][te] = fit.predict(values, names, te, dev, norms, theta)
        name = f'weights_{k}.npz'
        files[name] = fit.read.ir.tr.signature_targets.save(out, name, **weights)
    check(len(records) == (len(methods)-2)*4 and
          all(np.isfinite(v).all() and (v[..., 0] == 0).all() for v in all_raw.values()), 'OOF')
    probs = {k: combined(v, k.split('_')[0]) for k, v in all_raw.items()}
    files['cases.npz'] = fit.read.ir.tr.signature_targets.save(
        out, 'cases.npz', ids=values['ids'], group=group, action=values['action'],
        fold=fold, **probs, **{k+'_conditional': v for k, v in all_raw.items()})
    return files, records, methods


def main(out, observations, owner, panel, baseline):
    dev = fit.read.ir.tr.base.setup()
    key, values, masks, fold, group = fit.assemble(out, observations, owner, panel)
    meta = json.loads((baseline/'done.json').read_bytes())
    check(key == FEATURES == meta['features'] and meta['owner'] == fit.lev.OWNER
          and meta['converged'] and meta['script'] == digest(Path(fit.__file__)), 'M30 identity')
    with load(out, baseline, BASE) as previous:
        for name, val in [('ids', values['ids']), ('group', group), ('fold', fold),
                          ('action', values['action'])]:
            check(np.array_equal(val, previous[name]), 'M30 input '+name)
        files, records, methods = run(out, values, masks, fold, group, previous, dev)
    seal(out, script=digest(Path(__file__)), features=key, owner=fit.lev.OWNER,
         baseline=BASE, files=files, methods=methods, records=records, routes=ROUTES,
         converged=all(v['success'] for v in records.values()),
         max_allocated=torch.cuda.max_memory_allocated(), solver=fit.SOLVER,
         scope='First event only. Factor order is a probability model, not event chronology.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
