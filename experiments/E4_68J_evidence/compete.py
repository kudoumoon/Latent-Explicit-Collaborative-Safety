"""Shared subspaces with counterfactual and physical-reply objectives, parent-held folds."""
import json
from pathlib import Path
import sys
import time

import torch
import numpy as np

from experiments.E4_68F_relations import learn as f
from experiments.E4_68F_relations.closest import geometry as prior
from experiments.E4_68G_relations.feedback import supervision as replies
from experiments.E4_68G_relations.mapped import same_fold, inputs, setup
from .relation import CHAIN, Competition, MODES, references, objective


def fit(out, mode, seed, fold, obs, bank, target, feedback, owner, device):
    torch.manual_seed(seed)
    train, test = f.fold_ids(fold)
    ids = torch.as_tensor(train, device=device)
    labels = f.supervision(target, train, device)
    y = labels[0].cpu().numpy().astype(bool)
    extra = replies(feedback, train, y)
    labels += (torch.as_tensor(extra, device=device),)
    with np.load(owner/'owners.npz') as data:
        bounds = np.stack([data[k][train] for k in ('fixed', 'active')], 2)
    status = bounds[..., 1] < -.001
    f.check((status | (bounds[..., 0] >= -.001)).all() and
            np.array_equal(status.any(-1), y), 'ambiguous or inconsistent sources')
    labels += (torch.as_tensor(status, device=device, dtype=torch.float32),)
    net = Competition(mode).to(device)
    # Fixed across arms. An intercept only for the four response channels, never
    # for the risk outcome. Estimated from the current training parents alone.
    with torch.no_grad():
        net.reply.bias.copy_(torch.logit(labels[3].float().mean((0, 1, 2)), eps=1.e-6))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(seed+fold)
    trace, batches = [], []
    for epoch in range(f.EPOCHS):
        terms = []
        for batch in np.array_split(rng.permutation(len(train)//3), 3):
            local = torch.as_tensor((batch[:, None]*3+np.arange(3)).ravel(), device=device)
            selected = ids[local]
            sample = tuple(x.index_select(0, selected) for x in obs)
            supervised = tuple(a.index_select(0, local) for a in labels)
            h = None if mode in ('geo', 'chain_geo') else bank.index_select(0, selected)
            if mode in CHAIN:
                batches.append([epoch, int((supervised[4][..., 0] == 0).sum()), len(local)*34])
            opt.zero_grad(set_to_none=True)
            value, parts = objective(net(h, sample), supervised, mode)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            terms.append(parts)
            del h, sample, value
        trace.append(torch.stack(terms).mean(0).tolist())
    prefix = f'{mode}_{seed}_{fold}'
    with (out / (prefix+'.pt')).open('xb') as file:
        torch.save(dict(state=net.state_dict(), seed=seed, mode=mode, fold=fold,
                        train=train.tolist(), test=test.tolist(), losses=trace, batches=batches), file)
    net.eval()
    with torch.no_grad():
        selected = torch.as_tensor(test, device=device)
        sample = tuple(x.index_select(0, selected) for x in obs)
        h = None if mode in ('geo', 'chain_geo') else bank.index_select(0, selected)
        r, site, _, _, _, _, fixed, active, unpaired = net(h, sample)
        f.check(torch.allclose(fixed, fixed[::3].repeat_interleave(3, dim=0), atol=1e-6, rtol=0),
                'motion entered stationary component')
        donor = None if h is None else h.reshape(-1, 3, *h.shape[1:]).roll(-1, 1).reshape_as(h)
        swapped = net(donor, sample)[0]
        values = dict(risk=r.sigmoid(), site=site.reshape(-1, 34, 5, 30, 52),
                      fixed=fixed.sigmoid(), active=active.sigmoid(), unpaired=unpaired.sigmoid(),
                      swapped=swapped.sigmoid())
    print(prefix, [round(v, 6) for v in trace[-1]], flush=True)
    return test, {k: v.cpu().numpy() for k, v in values.items()}, trace


def main(out, prep, target, capture, mapper, feedback, owner, modes):
    device = setup()
    info = inputs(prep, capture)
    owners = f.sha(owner/'owners.npz')
    f.check(owners == '2c2829d883202cf9dfa9a36ea5c2161eef5e3804f576d5a9695953866ea6329b',
            'owner labels')
    start = time.monotonic()
    f.check(f.sha(mapper/'done.json') ==
            'af39ba4ce67f2c2ca7135578fba59344c7c251a99dfd0237958781840c28eca8', 'map pin')
    seal = json.loads((mapper/'done.json').read_bytes())
    f.check(f.sha(target) == '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
            'supervision edition')
    rep = feedback/'replies.npz'
    f.check(f.sha(rep) == 'b9ecdedd6447af9be123d4eb55e8d901ce2ded1e0a41ad30920585c17147008d',
            'physical reply edition')
    f.check(info['public'] == seal['public'] and f.sha(capture/'done.json') == seal['capture'],
            'features')
    with np.load(prep/'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        common = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, dtype=torch.float32, device=device),
                  *references(x, device))
    bank = f.hidden(capture, info['index'], device)
    files, report = {}, {}
    f.check(modes and len(set(modes)) == len(modes), 'arms')
    for name in modes:
        source = 'geo' if name in ('geo', 'chain_geo') else 'hy'
        avg = {}
        maps = [same_fold(mapper, seal, source, fold, device) for fold in range(4)]
        for seed in f.SEEDS:
            pred, seen = {}, np.zeros(39)
            for fold, edges in enumerate(maps):
                test, rows, trace = fit(out, name, seed, fold, (*common, *edges), bank, target, rep, owner, device)
                seen[test] += 1
                report[f'{name}_{seed}_{fold}'] = trace
                for key, x in rows.items():
                    if key not in pred:
                        pred[key] = np.empty((39, *x.shape[1:]), np.float32)
                    pred[key][test] = x
            f.check((seen == 1).all(), 'oof')
            f.write(out, f'{name}_{seed}', pred, files)
            for k, v in pred.items():
                if k not in avg:
                    avg[k] = v.astype(np.float64)
                else:
                    avg[k] += v
        f.write(out, name, {k: (v/len(f.SEEDS)).astype(np.float32) for k, v in avg.items()}, files)
        print('finished', name, time.monotonic()-start, flush=True)
    with (out/'training.json').open('x') as file:
        json.dump(report, file, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    for p in out.glob('*.pt'):
        files[p.name] = f.sha(p)
    result = dict(modes=modes, owners=owners, seeds=f.SEEDS, epochs=f.EPOCHS, files=files,
                  seconds=time.monotonic()-start, public=info['public'], target=f.sha(target),
                  index=info['index'], capture=seal['capture'], transport=f.sha(mapper/'done.json'),
                  replies=f.sha(rep), peak=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved())
    with (out/'done.json').open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:8]), sys.argv[8:] or list(MODES))
