"""M5 training. Current measurement kernel and five-slot directed local changes."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68G_relations.surface import view
from . import contrast_grid as grid, wide, witness_fit as fit
from .curve_model import ARMS, Curve
from .witness import readout
from .train import f, truth, setup, inputs, seal, TARGET, OWNERS, FIELD


def calibrate(gap, code):
    """Condition on fixed source state in training only, following M4's calibration."""
    x = -gap.detach().cpu().double()/grid.SCALE_M
    code = torch.as_tensor(code, device='cpu')
    f.check(set(code.unique().tolist()) == set(range(4)), 'four training states')
    center, scale = x.mean(), x.std(correction=0)
    f.check(scale.isfinite() and scale > 0, 'constant support')
    z = (x-center)/scale
    slope = torch.zeros(2, dtype=x.dtype, requires_grad=True)
    bias = torch.zeros_like(slope, requires_grad=True)
    opt = torch.optim.Adam([slope, bias], lr=.05)
    trace = []
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        fixed = code % 2
        estimate = z*slope[fixed] + bias[fixed]
        loss = F.binary_cross_entropy_with_logits(estimate, (code//2).double()) + .005*slope.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            slope.clamp_(min=0.)
        trace.append(float(loss.detach()))
    f.check(np.isfinite(trace).all(), 'curve calibration')
    rate = slope.detach()/scale
    return dict(weight=rate[:, None], bias=bias.detach()-rate*center, trace=trace)


def predict(net, x, bank, ids):
    with torch.no_grad():
        results = []
        for i in range(0, len(ids), 6):
            index = torch.as_tensor(ids[i:i+6], device=bank.device)
            v = net(None if net.arm == 'geometry' else bank[index], fit.batch(x, index))
            results.append({k: v[k].cpu() for k in ('gap', 'support')})
        return {k: torch.cat([row[k] for row in results]) for k in results[0]}


def train(net, x, bank, tr, targets, plan):
    trace = []
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    for ids, _ in plan:
        loc = np.searchsorted(tr, ids)
        f.check(np.array_equal(tr[loc], ids)
                and np.array_equal(loc, (loc[::3,None]+np.arange(3)).ravel())
                and not np.any(loc[::3]%3), 'unaligned training triples')
        subset = grid.Prepared(*(v[loc[::3]//3] for v in targets))
        ix = torch.as_tensor(ids, device=bank.device)
        v = net(None if net.arm == 'geometry' else bank[ix], fit.batch(x, ix))
        terms = grid.loss(v['gap'], subset)
        fit.update(net, opt, terms[0] if net.arm == 'nodelta' else terms.sum())
        trace.append(terms.detach().tolist())
        del terms, v
    f.check(np.isfinite(trace).all(), 'losses')
    return net.eval(), trace


def anchor(folder, meta, seed):
    path = folder/f'witness_{seed}.npz'
    f.check(f.sha(path) == meta['files'][path.name], 'reference fixed logit')
    with np.load(path) as z:
        fixed = z['fixed']
    f.check(fixed.shape == (39, 34) and np.isfinite(fixed).all(), 'fixed shape')
    return torch.from_numpy(fixed)


def pinned(out, folder):
    target = folder/'done.json'
    key = f.sha(target)
    entries = [s.split(None, 1) for s in (out/'dependencies').read_text().splitlines()]
    f.check([d for d, p in entries if Path(p) == target] == [key], 'reference receipt')
    return key


def main(out, data, group, prep, cap, target, owners, field, geo, reference, *, network=Curve):
    key = pinned(out, reference)
    meta = json.loads((reference/'done.json').read_bytes())
    f.check(meta['group'] == wide.GROUP and meta['dataset'] == wide.DATA and meta['geo'] == fit.GEO
            and meta['seeds'] == list(f.SEEDS) and meta['owners'] == OWNERS
            and meta['target'] == TARGET and meta['field'] == FIELD, 'M4 identity')
    device = setup()
    info = inputs(prep, cap)
    common, graphs, groups, masks, _ = fit.prepare(data, group, prep, field, geo, device)
    code = truth(target, owners)
    with np.load(prep/'public.npz') as src, np.load(owners) as o:
        action = src['action']
        measured = view(src, device)
        intervals = o['active']
    f.check(np.array_equal(intervals[..., 1] < -.001, code >= 2), 'active source label')
    bank = f.hidden(cap, info['index'], device)
    files, curves = {}, {}
    targets = []
    for k, mask in enumerate(masks):
        tr = np.flatnonzero(mask['core'])
        targets.append(grid.prepare(intervals[tr], action[tr], device))
    for seed in f.SEEDS:
        fixed = anchor(reference, meta, seed)
        for arm in ARMS:
            seen = np.zeros(39, int)
            records = {}
            for k, mask in enumerate(masks):
                tr, te = (np.flatnonzero(mask[q]) for q in ('core', 'test_core'))
                plan = wide.schedule(groups, mask, seed, k)['core']
                x = (common[0], *graphs[k], measured.center, measured.actions, measured.valid[:, -1])
                torch.manual_seed(seed)
                model, trace = train(network(arm).to(device), x, bank, tr, targets[k], plan)
                train_gap = predict(model, x, bank, tr)['gap']
                law = calibrate(train_gap, code[tr])
                tag = f'{arm}_{seed}_{k}'
                fit.nested.save(out, tag+'.pt', model, trace, tr, files, arm=arm, seed=seed,
                                fold=k, test=te.tolist(), readout=law)
                curves[tag] = dict(train=trace, rate=law['weight'].tolist(),
                                   intercept=law['bias'].tolist(), calibration=law['trace'])
                values = predict(model, x, bank, te)
                prob = readout(-values['gap'][..., None]/grid.SCALE_M, fixed[te], law)
                for name, val in {**values, **prob, 'fixed': fixed[te]}.items():
                    if name not in records:
                        records[name] = np.full((39, *val.shape[1:]), np.nan, np.float32)
                    records[name][te] = val.numpy()
                seen[te] += 1
                if network is not Curve:
                    score = values['support'].unflatten(0, (-1, 3))
                    f.check(torch.allclose(score, score[:, :1].expand_as(score), atol=1.e-5, rtol=0.),
                            'support changed across equal terminal views')
                del model
                print(tag, trace[-1], flush=True)
            f.check((seen == 1).all(), 'OOF roster')
            f.write(out, f'{arm}_{seed}', records, files)
    with (out/'training.json').open('x') as stream:
        json.dump(curves, stream, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    edition = {} if network is Curve else dict(architecture=network.__name__)
    seal(out, **edition, files=files, public=info['public'], group=wide.GROUP, dataset=wide.DATA,
         owners=OWNERS, target=TARGET, arms=ARMS, seeds=f.SEEDS, steps=wide.STEPS,
         fixed_from=key, capture=f.sha(cap/'done.json'), field=FIELD, geo=fit.GEO,
         peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
