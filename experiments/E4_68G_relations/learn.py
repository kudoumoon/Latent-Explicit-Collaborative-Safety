"""Shared subspaces with counterfactual and physical-reply objectives, parent-held folds."""
import json
from pathlib import Path
import sys
import time

import torch
import numpy as np

from experiments.E4_68F_relations import learn as f
from experiments.E4_68F_relations.closest import geometry as prior
from .feedback import supervision as replies
from .links import inputs, setup
from .model import Event, MODES, loss


def load_map(folder, device):
    path = folder / 'transport.npz'
    meta = json.loads((folder / 'done.json').read_bytes())
    f.check(f.sha(path) == meta['transport'], 'link digest')
    with np.load(path) as x:
        return tuple(torch.as_tensor(x[k], device=device) for k in ('index', 'weight'))


def features(prep, links, device):
    with np.load(prep / 'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        obs = f.geometry(*f.arrays(x, device))
    return (*obs, torch.as_tensor(g, dtype=torch.float32, device=device), *load_map(links, device))


def fit(out, mode, seed, fold, obs, bank, target, feedback, device):
    torch.manual_seed(seed)
    train, test = f.fold_ids(fold)
    ids = torch.as_tensor(train, device=device)
    labels = f.supervision(target, train, device)
    y = labels[0].cpu().numpy().astype(bool)
    extra = replies(feedback, train, y)
    labels += (torch.as_tensor(extra, device=device),)
    net = Event(mode).to(device)
    # Fixed across arms. An intercept only for the four response channels, never
    # for the risk outcome. Estimated from the current training parents alone.
    with torch.no_grad():
        net.reply.bias.copy_(torch.logit(labels[-1].float().mean((0, 1, 2)), eps=1.e-6))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(seed+fold)
    trace = []
    for epoch in range(f.EPOCHS):
        terms = []
        for batch in np.array_split(rng.permutation(len(train)//3), 3):
            local = torch.as_tensor((batch[:, None]*3+np.arange(3)).ravel(), device=device)
            selected = ids[local]
            sample = tuple(x.index_select(0, selected) for x in obs)
            supervised = tuple(a.index_select(0, local) for a in labels)
            h = None if mode == 'depth' else bank.index_select(0, selected)
            opt.zero_grad(set_to_none=True)
            value, parts = loss(net(h, sample), supervised, mode)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            terms.append(parts)
            del h, sample, value
        trace.append(torch.stack(terms).mean(0).tolist())
    prefix = f'{mode}_{seed}_{fold}'
    with (out / (prefix+'.pt')).open('xb') as file:
        torch.save(dict(state=net.state_dict(), seed=seed, mode=mode, fold=fold,
                        train=train.tolist(), test=test.tolist(), losses=trace), file)
    net.eval()
    with torch.no_grad():
        selected = torch.as_tensor(test, device=device)
        sample = tuple(x.index_select(0, selected) for x in obs)
        h = None if mode == 'depth' else bank.index_select(0, selected)
        r, site, point, reply, event, _ = net(h, sample)
        values = dict(risk=r.sigmoid(), site=site.reshape(-1, 34, 5, 30, 52),
                      point=point.reshape(-1, 34, 30, 52), reply=reply,
                      without=(r-event).sigmoid(),
                      mean_action=(r-event+event.mean(1, keepdim=True)).sigmoid(),
                      mean_history=(r-event+event.reshape(-1, 3, 34).mean(
                          1, keepdim=True).expand(-1, 3, -1).reshape_as(event)).sigmoid())
        if mode == 'early':
            for name in ('displaced', 'alternate'):
                edited = (h.roll(780, 2) if name == 'displaced' else
                          h.reshape(-1, 3, *h.shape[1:]).roll(1, 1).reshape_as(h))
                nr, ns = net(edited, sample)[:2]
                values[name] = nr.sigmoid()
                values[name+'_site'] = ns.reshape(-1, 34, 5, 30, 52)
                del edited
    print(prefix, [round(v, 6) for v in trace[-1]], flush=True)
    return test, {k: v.cpu().numpy() for k, v in values.items()}, trace


def main(out, prep, target, capture, links, feedback, modes):
    device = setup()
    info = inputs(prep, capture)
    f.check(modes and all(m in MODES for m in modes) and len(set(modes)) == len(modes), 'modes')
    f.check(f.sha(target) == '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
            'supervision edition')
    rep = feedback / 'replies.npz'
    f.check(f.sha(rep) == json.loads((feedback/'done.json').read_bytes())['replies'], 'replies')
    fm = json.loads((links/'done.json').read_bytes())
    f.check(info['public'] == fm['public'] and f.sha(capture/'done.json') == fm['capture'], 'map')
    t0 = time.monotonic()
    obs = features(prep, links, device)
    bank = None if modes == ['depth'] else f.hidden(capture, info['index'], device)
    files, report = {}, {}
    for mode in modes:
        avg = {}
        for seed in f.SEEDS:
            pred, seen = {}, np.zeros(39)
            for fold in range(4):
                test, rows, trace = fit(out, mode, seed, fold, obs, bank, target, rep, device)
                seen[test] += 1
                report[f'{mode}_{seed}_{fold}'] = trace
                for key, x in rows.items():
                    if key not in pred:
                        pred[key] = np.empty((39, *x.shape[1:]), np.float32)
                    pred[key][test] = x
            f.check((seen == 1).all(), 'oof')
            f.write(out, f'{mode}_{seed}', pred, files)
            for k, v in pred.items():
                if k not in avg:
                    avg[k] = v.astype(np.float64)
                else:
                    avg[k] += v
            del pred
        f.write(out, mode, {k: (v / len(f.SEEDS)).astype(np.float32) for k, v in avg.items()}, files)
        print('finished', mode, round(time.monotonic()-t0), 'peak', torch.cuda.max_memory_allocated(),
              flush=True)
    with (out/'training.json').open('x') as file:
        json.dump(report, file, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    for p in out.glob('*.pt'):
        files[p.name] = f.sha(p)
    seal = dict(modes=modes, seeds=f.SEEDS, epochs=f.EPOCHS, files=files, seconds=time.monotonic()-t0,
                public=info['public'], target=f.sha(target), index=info['index'],
                capture=None if bank is None else fm['capture'], transport=fm['transport'],
                replies=f.sha(rep), peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())
    with (out/'done.json').open('x') as file:
        json.dump(seal, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7:])
