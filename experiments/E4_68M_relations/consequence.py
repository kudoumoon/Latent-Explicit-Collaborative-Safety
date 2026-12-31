"""M33. Learn an effective planar displacement by its action consequences.

OUT DATA TRANSFER SITE CAP B1 B2 B9 B10. No measured motion target or execution.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import indirect_read as ir, ray_motion as ray
from .binding_swap import SITE
from .leverage import check, load, pinned, seal, digest
from .signature_targets import save

ARMS = ('geometry', 'local', 'shifted', 'broadcast', 'pooled')
R = .20
REG = .001
STEPS = 64


def layout(x):
    z = x['z']
    fields = ray.estimate(dict(x, valid=z > 0))
    bases = np.stack([ray.motion_basis(acts) for acts in fields.action])
    # Predict in camera coordinates before restricting to the movement plane.
    # Singular vectors provide no input features and the projection is sign invariant.
    check(np.allclose(bases @ bases.transpose(0, 2, 1), fields.plane), 'movement plane')
    geom = np.concatenate([np.arcsinh(fields.point/R), fields.normal, fields.normal_valid[..., None],
                           fields.observed.transpose(0, 2, 1),
                           np.arcsinh(fields.delta.transpose(0, 2, 1)/R)], -1)
    p = fields.point @ fields.plane
    height = np.maximum(np.linalg.norm(fields.point-p, axis=-1)-.30, 0.)
    return geom, p, height, fields.plane, fields.action, fields.valid


def swept(point, height, action, velocity):
    """N samples, A actions, 3D planar vectors. Final axis of height is absent."""
    relative = action-velocity[:, None]
    norm2 = (relative*relative).sum(-1)
    dot = (point[:, None]*relative).sum(-1)
    time = (dot/torch.where(norm2 > 0., norm2, 1.)).clamp(0., 1.)
    delta = point[:, None]-relative*time[..., None]
    z = height[:, None, None].expand_as(delta[:, :, :1])
    return torch.linalg.vector_norm(torch.cat([delta, z], -1), dim=-1)-R


def violation(gap, lower, upper):
    return torch.relu(gap-upper)-torch.relu(lower-gap)


def train(design, p, height, action, plane, lower, upper, mass, average):
    # Every history contributes equally. The same action affects every measured site.
    theta = torch.nn.Parameter(design.new_zeros(design.size(1), 3))
    opt = torch.optim.LBFGS([theta], max_iter=STEPS, line_search_fn='strong_wolfe',
                            tolerance_grad=1.e-8, tolerance_change=1.e-11)
    trace = []

    def closure():
        opt.zero_grad(set_to_none=True)
        velocity = ((design @ theta)[:, None] @ plane).squeeze(1)*R
        gap = swept(p, height, action, velocity)
        if average is not None:
            gap = average @ gap
        square = (violation(gap, lower, upper)/R).square().mean(1)
        loss = mass @ square+.5*REG*theta.square().sum()
        loss.backward()
        trace.append(torch.stack([loss.detach(), theta.grad.norm()]))
        return loss

    opt.step(closure)
    closure()
    record = torch.stack(trace).cpu().numpy()
    check(np.isfinite(record).all() and record[-1, 0] <= record[0, 0]+1.e-10, 'fit failed')
    return theta.detach().cpu().numpy(), record, int(opt.state[theta]['n_iter'])


def appearance(arm, hidden, row, site):
    if arm == 'broadcast':
        return hidden.mean(1, dtype=np.float64)[row]
    if arm == 'shifted':
        site = 52*(site//52)+(site+26) % 52
    return hidden[row, site]


def design(columns, params):
    result = [np.ones((len(columns[0]), 1))]
    for j, col in enumerate(columns):
        mu, scale = params[j]
        result.append((col-mu)/scale)
    return np.concatenate(result, 1)


def standardize(columns):
    params = []
    for col in columns:
        mu = col.mean(0, dtype=float)
        scale = np.linalg.norm(col-mu)/np.sqrt(len(col))
        check(scale > 0 and np.isfinite(scale), 'feature scale')
        params.append((mu, scale))
    return params


def fit_models(out, dev, x, hidden, labels, fold):
    geom, p, height, plane, action, valid = layout(x)
    mask = labels['masks_active']
    lo, hi = labels['lower_m'], labels['upper_m']
    check(np.array_equal(fold[:39], labels['fold']) and not (mask & ~valid).any()
          and np.all(mask.sum(1) > 0), 'F3 train grid')
    models, states, files = {}, {}, {}

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float64, device=dev)

    for k in range(4):
        tr = np.flatnonzero(fold[:39] != k)
        row, site = np.nonzero(mask & (fold[:39, None] != k))
        check(np.array_equal(np.unique(row), tr), 'fold ownership')
        l, u = lo[row, :, site], hi[row, :, site]
        check((l <= u).all() and np.isfinite(l+u).all(), 'training intervals')
        avg = (tr[:, None] == row).astype(float)
        avg /= avg.sum(1, keepdims=True)
        weights = dict(tr=tr, test=np.flatnonzero(fold == k))
        common = tuple(tensor(a) for a in (p[row, site], height[row, site], action[row], plane[row]))
        for arm in ARMS:
            cols = [geom[row, site]]
            if arm != 'geometry':
                cols.append(appearance(arm, hidden, row, site))
            params = standardize(cols)
            inp = tensor(design(cols, params))
            if arm == 'pooled':
                targets = [avg @ l, avg @ u, np.ones(len(tr))/len(tr), avg]
            else:
                targets = [l, u, avg.mean(0)]
            v = [tensor(a) for a in targets]
            if len(v) == 3:
                v.append(None)
            w, trace, steps = train(inp, *common, *v)
            del inp
            key = arm+'_'+str(k)
            states[key] = dict(iterations=steps, calls=len(trace), first=trace[0, 0].item(),
                               last=trace[-1, 0].item(), final_gradient=trace[-1, 1].item(),
                               histories=len(tr), sites=len(row))
            models[k, arm] = params, w
            weights[arm+'_coef'] = w
            weights[arm+'_trace'] = trace
            for j, (mu, scale) in enumerate(params):
                weights[f'{arm}_mean_{j}'] = mu
                weights[f'{arm}_scale_{j}'] = scale
            print(key, states[key], flush=True)
        name = f'weights_{k}.npz'
        files[name] = save(out, name, **weights)
    return models, states, files


def native(raw, dev):
    # The final slot already has temporal context. No previous image is relabelled as current.
    check(ir.wb.TAPS[-1] == 48, 'last tap')
    return ir.wb.select(raw, np.arange(1), dev)[0, -1].cpu().numpy()


@torch.no_grad()
def predict(models, fold, x, ids, folders, first, dev):
    n = len(ids)
    geom, _, _, plane, _, _ = layout(x)
    output = {a: np.full((n, 1560, 3), np.nan) for a in ARMS}
    for i, h in enumerate(ids):
        if i < 39:
            buf = first[i]
        else:
            raw = torch.empty((1, len(ir.wb.TAPS), 1560, 6144), dtype=ir.wb.DT)
            ir.choice.recover_points(int(h), folders, raw)
            buf = native(raw, dev)
            del raw
        check(np.isfinite(buf).all(), 'nonfinite field')
        hidden = torch.as_tensor(buf, device=dev).double()
        for arm in ARMS:
            params, w = models[fold[i], arm]
            val = torch.as_tensor(design([geom[i]], params) @ w[:geom.shape[-1]+1], device=dev)
            if arm != 'geometry':
                mu, scale = params[1]
                view = hidden
                if arm == 'broadcast':
                    view = hidden.mean(0, keepdim=True)
                elif arm == 'shifted':
                    view = hidden.view(30, 52, -1).roll(26, 1).flatten(0, 1)
                val = val+((view-torch.as_tensor(mu, device=dev))/scale @
                           torch.as_tensor(w[-6144:], device=dev))
            output[arm][i] = val.cpu().numpy() @ plane[i]*R
        if i % 20 == 0:
            print('predict', i+1, flush=True)
    check(all(np.isfinite(v).all() for v in output.values()), 'incomplete predictions')
    return output


def main(out, data, reference, site, cap, *batches):
    ids, x = ir.public_inputs(data)
    check(np.array_equal(ids[:39], np.arange(39)), 'training prefix')
    check(pinned(out, site) == SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'source labels')
    with load(out, reference, ir.PINS['fit']) as z:
        fold = z['fold'][ids]
        check(np.array_equal(np.flatnonzero(z['eligible']), ids), 'development roster')
    pins = json.loads((reference/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    dev = ir.tr.base.setup()
    first = np.empty((39, 1560, 6144), dtype=np.float32)
    folders = (cap, *batches)
    for i, (h, raw) in enumerate(ir.stream(ids[:39], folders)):
        check(i == h, 'row order')
        first[i] = native(raw, dev)
    with np.load(site/'sites.npz') as z:
        models, states, files = fit_models(out, dev, {k: v[:39] for k, v in x.items()}, first,
                                          z, fold)
    fields = predict(models, fold, {k: v[ids] for k, v in x.items()}, ids, folders, first, dev)
    files['cases.npz'] = save(out, 'cases.npz', ids=ids, fold=fold, **fields)
    seal(out, script=digest(Path(__file__)), site=SITE, captures=pins, fit=ir.PINS['fit'],
         data=ir.tr.wide.DATA, arms=ARMS, files=files, fits=states, iterations=STEPS, ridge=REG,
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='F3 fold training only. Planar effective velocity, not measured object motion.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
