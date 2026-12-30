"""Fit M4 on F3 only with the connected component split and shared geometry maps."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68G_relations.links import inputs, setup
from experiments.E4_68L_evidence import nested
from . import wide
from .train import f, TARGET, OWNERS, FIELD, truth, seal
from .witness import ARMS, Fixed, Witness, calibrate, local_loss, summary, readout

GEO = '6798941390e0339fa9ade1169fe2e5236a177e47f522108958d6dcf395cbe0fd'


def prepare(data, group, prep, field, geo, device):
    view, groups, masks, y = wide.read(data, group)
    f.check(f.sha(geo/'done.json') == GEO and f.sha(field/'done.json') == FIELD, 'maps')
    info = json.loads((geo/'done.json').read_bytes())
    geom = json.loads((field/'done.json').read_bytes())
    f.check(info['group'] == wide.GROUP and info['arm'] == 'geometry'
            and f.sha(field/'public.npz') == geom['files']['public.npz'], 'frozen inputs')
    common, actions = nested.common_inputs(prep, device)
    with np.load(field/'public.npz') as v:
        f.check(np.array_equal(actions, v['action']) and np.array_equal(actions, view['action'][:39]),
                'candidate rows')
        other = tuple(torch.as_tensor(v[k], device=device) for k in ('sphere', 'motion'))
    graphs = []
    for k, mask in enumerate(masks):
        path, link = geo/f'map_{k}.npz', geo/f'link_{k}.pt'
        f.check(all(f.sha(p) == info['files'][p.name] for p in (path, link)), 'mapper seal')
        saved = torch.load(link, weights_only=True, map_location='cpu')
        f.check(saved['train'] == np.flatnonzero(mask['core']).tolist(), 'mapper training subset')
        with np.load(path) as v:
            graphs.append(tuple(torch.as_tensor(v[key][:39], device=device) for key in ('index','weight')))
    return (*common, *other), graphs, groups, masks, y[:39]


def batch(x, rows):
    return tuple(v[rows] for v in x)


def update(net, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
    opt.step()


def fit_fixed(x, plan, code):
    device = x[0].device
    net = Fixed().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for ids, _ in plan:
        target = torch.as_tensor(code[ids] % 2, device=device, dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(net(batch(x, ids)), target)
        update(net, opt, loss)
        trace.append(float(loss.detach()))
    return net.eval(), trace


def fit_local(net, x, bank, plan, tr, where, labels):
    device = x[0].device
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for ids, _ in plan:
        local = np.searchsorted(tr, ids)
        f.check(np.array_equal(tr[local], ids) and np.all(ids.reshape(-1, 3) % 3 == np.arange(3)),
                'complete training triples')
        rows = torch.as_tensor(ids, device=device)
        values = net(None if net.arm == 'geometry' else bank[rows], batch(x, rows))
        loss, stats = local_loss(values, where[local], labels[local], net.arm)
        update(net, opt, loss)
        trace.append(stats.tolist())
        del values, loss
    f.check(np.isfinite(trace).all(), 'witness loss')
    return net.eval(), trace


@torch.no_grad()
def frozen(net, x, bank, rows):
    result = []
    for start in range(0, len(rows), 6):
        ix = torch.as_tensor(rows[start:start+6], device=x[0].device)
        values = net(None if net.arm == 'geometry' else bank[ix], batch(x, ix))
        result.append({k: v.cpu() for k, v in values.items()})
    return {k: torch.cat([d[k] for d in result]) for k in result[0]}


def margins(values, arm):
    return summary(values['avail'], values['point'], unbound=arm == 'unbound')


def main(out, data, group, prep, cap, target, owners, field, geo):
    device = setup()
    info = inputs(prep, cap)
    public, graphs, groups, masks, y = prepare(data, group, prep, field, geo, device)
    code = truth(target, owners)
    f.check(np.array_equal(y, code > 0), 'action hazards')
    bank = f.hidden(cap, info['index'], device)
    files, curves = {}, {}
    for seed in f.SEEDS:
        seen = np.zeros(39, int)
        records = {a: {} for a in ARMS}
        for k, mask in enumerate(masks):
            train = np.flatnonzero(mask['core'])
            test = np.flatnonzero(mask['test_core'])
            seen[test] += 1
            plan = wide.schedule(groups, mask, seed, k)['core']
            _, where, labels = f.supervision(target, train, device)
            f.check(not ((labels == 1).any(-1).cpu().numpy() & (code[train] < 2)).any(),
                    'local penetration without active source')
            x = (*public, *graphs[k])
            torch.manual_seed(seed)
            fixed, losses = fit_fixed(x, plan, code)
            prefix = f'{seed}_{k}'
            nested.save(out, 'fixed_'+prefix+'.pt', fixed, losses, train, files, seed=seed)
            with torch.no_grad():
                fixed_logit = fixed(batch(x, test)).cpu()
            curves['fixed_'+prefix] = losses
            for name in ARMS[:-1]:
                torch.manual_seed(seed)
                net, trace = fit_local(Witness(name).to(device), x, bank, plan, train, where, labels)
                training = frozen(net, x, bank, train)
                fitted = {}
                for arm in ((name, 'unbound') if name == 'witness' else (name,)):
                    fitted[arm] = calibrate(margins(training, arm), torch.from_numpy(code[train]))
                del training
                values = frozen(net, x, bank, test)
                for arm, law in fitted.items():
                    prob = readout(margins(values, arm), fixed_logit, law)
                    for key, tensor in {**values, **prob, 'fixed': fixed_logit}.items():
                        if key not in records[arm]:
                            records[arm][key] = np.full((39, *tensor.shape[1:]), np.nan, np.float32)
                        records[arm][key][test] = tensor.numpy()
                    curves[arm+'_'+prefix] = dict(local=trace, slope=law['weight'].tolist(),
                                                  offset=law['bias'].tolist(), loss=law['trace'])
                nested.save(out, name+'_'+prefix+'.pt', net, trace, train, files, seed=seed,
                            arm=name, fold=k, readout=fitted, test=test.tolist())
                print(name, prefix, trace[-1], flush=True)
                del net, values
        f.check((seen == 1).all(), 'OOF roster')
        for arm, arrays in records.items():
            f.write(out, f'{arm}_{seed}', arrays, files)
        del records
    with (out/'training.json').open('x') as stream:
        json.dump(curves, stream, allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out, files=files, arms=ARMS, group=wide.GROUP, dataset=wide.DATA, public=info['public'],
         capture=f.sha(cap/'done.json'), target=TARGET, owners=OWNERS, field=FIELD, geo=GEO,
         seeds=f.SEEDS, steps=wide.STEPS, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
