"""M33 arithmetic audit. OUT TRAIN SCORE DATA SITE CACHE. No fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import consequence as c, consequence_swap as parent, binding_swap as b
from .consequence_score import action_gap
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save


def gradients(design, weight, args, device):
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)
    x = tensor(design)
    v = tensor(weight).requires_grad_()
    p, height, action, plane, lo, hi, avg = map(tensor, args)
    velocity = ((x @ v)[:, None] @ plane).squeeze(1)*c.R
    gap = c.swept(p, height, action, velocity)
    lower, upper = avg @ lo, avg @ hi
    delta = c.violation(avg @ gap, lower, upper)
    mass = v.new_ones(len(avg))/len(avg)
    loss = mass @ (delta/c.R).square().mean(1)+.5*c.REG*v.square().sum()
    near = gap+c.R < 1.e-6
    # Decompose the exact same gradient. No edits to forward values.
    all_grad, = torch.autograd.grad(loss, v, retain_graph=True)
    weights, = torch.autograd.grad(loss, gap, retain_graph=True)
    part, = torch.autograd.grad(gap, v, grad_outputs=weights*near)
    return loss.item(), all_grad.cpu().numpy(), part.cpu().numpy(), gap.detach().cpu().numpy()


def main(out, train, score, data, site, cache):
    dev = c.ir.tr.base.setup()
    ids, x = c.ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'F3 prefix')
    check(pinned(out, cache) == b.CACHE and pinned(out, site) == b.SITE, 'input manifests')
    info = json.loads((cache/'done.json').read_bytes())
    check(digest(site/'sites.npz') == json.loads((site/'done.json').read_bytes())['files']['sites.npz'],
          'site labels')
    check(digest(train/'weights_1.npz') ==
          json.loads((train/'done.json').read_bytes())['files']['weights_1.npz'], 'weights')
    with load(out, train, parent.TRAIN) as fit, load(out, score, parent.SCORE) as s, \
            np.load(site/'sites.npz') as loc, np.load(train/'weights_1.npz') as w:
        tr = w['tr']
        te = np.flatnonzero(fit['fold'][:39] == 1)
        check(np.array_equal(tr, np.flatnonzero(fit['fold'][:39] != 1)), 'split')
        mask = loc['masks_active']
        h, j = np.nonzero(mask & (loc['fold'][:, None] != 1))
        l, u = loc['lower_m'][h, :, j], loc['upper_m'][h, :, j]
        params = [(w[f'pooled_mean_{n}'], w[f'pooled_scale_{n}']) for n in range(2)]
        trace, theta = w['pooled_trace'], w['pooled_coef']
        old = fit['pooled'][:39]
        valid = s['valid'][:39]
        prior = s['pooled_gap']
    avg = (tr[:, None] == h).astype(float)
    avg /= avg.sum(1, keepdims=True)
    geom, p, height, plane, action, _ = c.layout({k: v[:39] for k, v in x.items()})
    arrays = dict(hist=h, site=j)
    report = {}
    readings = {}
    for norm in ('cpu', 'cuda'):
        block = np.empty((len(h), 6144), dtype=np.float32)
        drift = 0.
        flips = 0
        for i in range(39):
            name = f'{i:03d}.pt'
            native = b.core_taps.read(cache/name, info['files'][name], info['shape'][1:])
            a = c.native(native[None], torch.device(norm))
            if i in tr:
                block[h == i] = a[j[h == i]]
            else:
                vel = c.design([geom[i], a], params) @ theta @ plane[i]*c.R
                drift = max(drift, float(np.max(np.abs(vel-old[i]))))
                fresh = action_gap(p[i:i+1], height[i:i+1], action[i:i+1], vel[None])[0]
                flips += int(np.sum(((fresh < -.001) != (prior[i] < -.001)) & valid[i, None]))
        design = c.design([geom[h, j], block], params)
        for compute in ('cpu', 'cuda'):
            key = norm+'_'+compute
            objective, grad, part, gap = gradients(design, theta,
                (p[h, j], height[h, j], action[h], plane[h], l, u, avg), torch.device(compute))
            rows, moves = np.where(gap+c.R < 1.e-6)
            targets = np.column_stack([h[rows], j[rows], moves]).tolist()
            check(np.isfinite(grad).all() and np.isfinite(gap).all(), 'arithmetic')
            arrays[key+'_grad'], arrays[key+'_part'], arrays[key+'_gap'] = grad, part, gap
            readings[key] = grad-part
            report[key] = dict(objective=objective, norm=float(np.linalg.norm(grad)),
                               part=float(np.linalg.norm(part)), sites=targets,
                               distances_m=(gap[rows, moves]+c.R).tolist(),
                               oof_max_motion_error=drift, oof_support_flips=flips)
    for key, row in report.items():
        row['gradient_delta'] = float(np.linalg.norm(arrays[key+'_grad']-arrays['cuda_cuda_grad']))
        row['remaining_delta'] = float(np.linalg.norm(readings[key]-readings['cuda_cuda']))
    pin = save(out, 'cases.npz', **arrays)
    seal(out, script=digest(Path(__file__)), files={'cases.npz': pin}, fit=parent.TRAIN,
         scoring=parent.SCORE, site=b.SITE, cache=b.CACHE, results=report, archived=trace[-1].tolist(),
         histories=len(tr), checked_oof=len(te), training_centres=len(h),
         scope='F3 pooled fold 1, fixed averaging loss and final weights. Keys norm and gradient '
               'device. OOF support uses CPU FP64 projection after either normalization. '
               'Near-axis terms are decomposed, never omitted from the objective.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
