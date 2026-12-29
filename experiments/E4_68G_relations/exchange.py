"""Frozen G replay. Separate changes of attention from changes of local votes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from experiments.E4_68F_relations.exchange import Pack, samples, reduce_rows
from experiments.E4_68F_relations.learn import SEEDS, fold_ids, check, hidden, sha
from .learn import features
from .links import setup, inputs
from .model import Event


def event(net, q, vote):
    mu = (q * vote).sum(-1)
    var = (q * (vote - mu[..., None]).square()).sum(-1)
    return net.pool(torch.stack((mu, var), -1)).squeeze(-1)


def decompose(net, q, vote, q_new, vote_new):
    # Two paths through the cross-product. Average both paths to prevent ordering bias.
    full = event(net, q, vote)
    changed = event(net, q_new, vote_new)
    address = .5*(full-event(net, q_new, vote)+event(net, q, vote_new)-changed)
    value = .5*(full-event(net, q, vote_new)+event(net, q_new, vote)-changed)
    return address, value


def inspect(net, x, featureset):
    fields = []
    handle = net.fields.register_forward_hook(lambda module, args, result: fields.append(result))
    try:
        r, site, _, _, loc, _ = net(x, featureset)
    finally:
        handle.remove()
    vote = fields[0][..., 1]
    attention = featureset[2] + fields[0][..., 3] if net.mode == 'separate' else site.flatten(2)
    q = attention.softmax(-1)
    check((loc - event(net, q, vote)).abs().max() < 1.e-5, 'factored pool')
    return r, q, vote


def summarize(rows):
    summary = reduce_rows(rows)
    for name in {r['name'] for r in rows}:
        sub = [r for r in rows if r['name'] == name]
        for key in ('address', 'value', 'abs_address', 'abs_value', 'abs_effect'):
            summary[name][key] = float(np.mean([r[key] for r in sub]))
    for key in ('matched_vs_clear', 'true_vs_shifted'):
        a, b = key.split('_vs_')
        aa = {(r['h'], r['k'], r['d']): r for r in rows if r['name'] == a}
        bb = {(r['h'], r['k'], r['d']): r for r in rows if r['name'] == b}
        check(aa.keys() == bb.keys(), 'mismatched controls')
        for field in ('effect', 'selectivity', 'address', 'value', 'abs_effect'):
            v = [aa[j][field] - bb[j][field] for j in aa if aa[j][field] is not None]
            summary[key].setdefault(field, {}).update(mean=float(np.mean(v)), median=float(np.median(v)))
    return summary


@torch.no_grad()
def main(out, root, prep, capture, target, links, modeldir, modes):
    device = setup()
    info = inputs(prep, capture)
    train = json.loads((modeldir/'done.json').read_bytes())
    check(train['capture'] == sha(capture/'done.json') and train['target'] == sha(target)
          and train['public'] == info['public'] and train['transport'] == sha(links/'transport.npz'),
          'crossed replay artifacts')
    with np.load(target) as t, np.load(prep/'public.npz') as public:
        y, action = t['y'], public['action']
    obs = features(prep, links, device)
    bank = hidden(capture, info['index'], device)
    cases = list(samples(Pack(root), y, action, obs, bank))
    check(len(cases) == 90, 'F roster')
    complete, report = [], {}
    for mode in modes:
        for seed in SEEDS:
            prefix = f'{mode}_{seed}'
            saved = modeldir/(prefix+'.npz')
            check(sha(saved) == train['files'][saved.name], 'prediction seal')
            with np.load(saved) as x:
                p, s = x['risk'], x['site']
            rows = []
            drift, error = 0., 0.
            for fold in range(4):
                cp = modeldir/f'{prefix}_{fold}.pt'
                check(sha(cp) == train['files'][cp.name], 'checkpoint seal')
                state = torch.load(cp, weights_only=True, map_location='cpu')
                check(state['test'] == fold_ids(fold)[1].tolist(), 'split')
                net = Event(mode).to(device)
                net.load_state_dict(state['state'])
                net.eval()
                for g, h, k, d, stable, masks, energy, bias, valid in cases:
                    if g % 4 != fold:
                        continue
                    ids = [h, k]
                    image = bank[ids]
                    z = tuple(x[ids] for x in obs)
                    r, q, v = inspect(net, image, z)
                    drift = max(drift, float(np.abs(r.sigmoid().cpu().numpy()-p[ids]).max()))
                    old = r.cpu().numpy().astype(float)
                    top = np.argsort(-s[h, d, 4].ravel(), kind='stable')[:4]
                    for name, address in {**masks, 'nominated': top}.items():
                        edited = image.clone()
                        edited[:, :, address] = image[:, :, address].flip(0)
                        nr, nq, nv = inspect(net, edited, z)
                        a, val = decompose(net, q, v, nq, nv)
                        error = max(error, (r-nr-a-val).abs().max().item())
                        edits = torch.stack((r-nr, a, val)).cpu().numpy().astype(float)
                        diff, weight, value = edits[:, 0] - edits[:, 1]
                        ctrl = float(diff[stable[0]]) if stable else None
                        rows.append(dict(model=prefix, parent=g+1, h=h, k=k, d=d, name=name,
                                         tiles=len(address), energy=float(energy[address].mean()),
                                         valid=float(valid[address].mean()), penalty=float(bias[address].mean()),
                                         overlap=len(np.intersect1d(address, masks['true'])),
                                         original=old[0, d]-old[1, d], effect=diff[d],
                                         address=weight[d], value=value[d], abs_address=abs(weight[d]),
                                         abs_value=abs(value[d]), abs_effect=abs(diff[d]),
                                         drop=edits[0, 0, d], rise=-edits[0, 1, d], delta_component=None,
                                         stable_effect=ctrl, selectivity=None if ctrl is None else diff[d]-ctrl))
            check(drift < 1.e-5 and error < 1.e-5, 'frozen replay mismatch')
            result = summarize(rows)
            check(result['matched']['n'] == 89 and result['matched_vs_clear']['selectivity']['n'] == 61,
                  'physical controls')
            report[prefix] = dict(replay_error=drift, decomposition_error=error, **result)
            complete.extend(rows)
            print(prefix, drift, error, flush=True)
    with (out/'interventions.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(complete[0]))
        writer.writeheader()
        writer.writerows(complete)
    with (out/'done.json').open('x') as stream:
        json.dump(dict(results=report, private=sha(out/'interventions.csv'),
                       train=sha(modeldir/'done.json'), peak=torch.cuda.max_memory_allocated()),
                  stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:8]), sys.argv[8:])
