"""G8. Separate transport from refitting and repeat G3's paired spatial interventions.

The trained maps are held fixed during local HY edits. No target informs prediction.
The reference and matched masks are private scoring interventions, not online queries.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .exchange import inspect, decompose, summarize, Pack, samples, Event
from .learn import f, prior
from .links import inputs, setup
from .mapped import ARMS, same_fold
from .posterior import private_csv
from .switches import TARGETS


RESET = {'learned': 'reset', 'geolink': 'georeset'}


def reset_address(index, weight):
    """Keep every surviving edge and its mass. Only change its destination tile."""
    f.check(index.shape == weight.shape and index.ndim == 4 and
            index.dtype == torch.int32 and weight.dtype == torch.float32 and
            ((index == -1) == (weight == 0)).all() and (weight >= 0).all() and
            ((index >= -1) & (index < index.shape[2])).all() and
            (weight.sum(-1) <= 1.000001).all(), 'edges')
    origin = torch.arange(index.shape[2], device=index.device, dtype=index.dtype)[None, None, :, None]
    return torch.where(index >= 0, origin, -1), weight


def common_inputs(prep, device):
    with np.load(prep/'public.npz') as x:
        g = prior(x['z'], x['valid'], x['k'], x['action'])
        common = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, dtype=torch.float32, device=device))
        return common, x['action']


def checkpoint(folder, meta, prefix, seed, mode, fold, device, factory=Event):
    path = folder/f'{prefix}_{fold}.pt'
    f.check(f.sha(path) == meta['files'][path.name], 'weight digest')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    train, test = f.fold_ids(fold)
    f.check(saved['test'] == test.tolist() and saved['train'] == train.tolist()
            and (saved['seed'], saved['fold'], saved['mode']) == (seed, fold, mode), 'fold identity')
    net = factory(mode).to(device)
    net.load_state_dict(saved['state'])
    return net.eval(), test


def paired_rows(net, prefix, cases, fold, bank, obs, p, site):
    """Read the same cohort in both directions, including the matched stable action."""
    drift, error, rows = 0., 0., []
    for g, h, k, d, stable, masks, energy, bias, valid in cases:
        if g % 4 != fold:
            continue
        ids = [h, k]
        image = bank[ids]
        z = tuple(x[ids] for x in obs)
        r, q, v = inspect(net, image, z)
        drift = max(drift, float(np.abs(r.sigmoid().cpu().numpy()-p[ids]).max()))
        old = r.cpu().numpy().astype(float)
        top = np.argsort(-site[h, d, 4].ravel(), kind='stable')[:4]
        for name, address in {**masks, 'nominated': top}.items():
            edited = image.clone()
            edited[:, :, address] = image[:, :, address].flip(0)
            nr, nq, nv = inspect(net, edited, z)
            a, val = decompose(net, q, v, nq, nv)
            error = max(error, (r-nr-a-val).abs().max().item())
            edits = torch.stack((r-nr, a, val)).cpu().numpy().astype(float)
            diff, weight, value = edits[:, 0] - edits[:, 1]
            j = stable[0] if stable else None
            rows.append(dict(model=prefix, parent=g+1, h=h, k=k, d=d, name=name,
                             tiles=len(address), energy=float(energy[address].mean()),
                             valid=float(valid[address].mean()), penalty=float(bias[address].mean()),
                             overlap=len(np.intersect1d(address, masks['true'])),
                             original=old[0, d]-old[1, d], effect=diff[d],
                             address=weight[d], value=value[d], abs_address=abs(weight[d]),
                             abs_value=abs(value[d]), abs_effect=abs(diff[d]),
                             drop=edits[0, 0, d], rise=-edits[0, 1, d], delta_component=None,
                             stable=j, stable_effect=None if j is None else diff[j],
                             stable_address=None if j is None else weight[j],
                             stable_value=None if j is None else value[j],
                             selectivity=None if j is None else diff[d]-diff[j]))
    f.check(drift < 1.e-5 and error < 1.e-5, 'paired replay or decomposition')
    return rows, drift, error


def contrast(rows):
    """Difference of related and control effects, minus that of a stable equal-length action."""
    lookup = {(r['h'], r['k'], r['d'], r['name']): r for r in rows}
    f.check(len(rows) == len(lookup), 'duplicate intervention')
    result = summarize(rows)
    parts = {'address': [], 'value': []}
    for r in rows:
        if r['name'] != 'matched' or r['stable'] is None:
            continue
        other = lookup[r['h'], r['k'], r['d'], 'clear']
        f.check(other['stable'] == r['stable'], 'stable control')
        for key, data in parts.items():
            data.append((r[key]-r['stable_'+key]) - (other[key]-other['stable_'+key]))
        f.check(abs(sum(v[-1] for v in parts.values()) - (r['selectivity']-other['selectivity']))
                < 8.e-5, 'component mismatch')
    f.check(result['matched']['n'] == 89 and len(parts['address']) == 61, 'fixed cohort')
    for name, data in parts.items():
        result['matched_vs_clear']['selective_'+name] = dict(
            n=len(data), mean=float(np.mean(data)), positive=int((np.asarray(data) > 0).sum()))
    return result


def read(net, image, obs):
    r, s, pt, reply, event, _ = net(image, obs)
    return dict(risk=r.sigmoid(), site=s.reshape(-1, 34, 5, 30, 52),
                point=pt.reshape(-1, 34, 30, 52), reply=reply, without=(r-event).sigmoid())


@torch.no_grad()
def main(out, root, prep, capture, target, mapper, trained):
    device = setup()
    info = inputs(prep, capture)
    train = json.loads((trained/'done.json').read_bytes())
    seal = json.loads((mapper/'done.json').read_bytes())
    f.check(train['capture'] == seal['capture'] == f.sha(capture/'done.json') and
            train['public'] == seal['public'] == info['public'] and
            train['transport'] == f.sha(mapper/'done.json') and
            train['target'] == f.sha(target) == TARGETS and
            train['design'] == {k: list(v) for k, v in ARMS.items()}, 'mapped inputs')
    common, action = common_inputs(prep, device)
    bank = f.hidden(capture, info['index'], device)
    with np.load(target) as t:
        cases = list(samples(Pack(root), t['y'], action, common, bank))
    f.check(len(cases) == 90, 'F roster')
    complete, report, files = [], {}, {}
    for name, (source, mode) in ARMS.items():
        maps = [same_fold(mapper, seal, source, fold, device) for fold in range(4)]
        avg = {}
        for seed in f.SEEDS:
            prefix = f'{name}_{seed}'
            saved = trained/(prefix+'.npz')
            f.check(f.sha(saved) == train['files'][saved.name], 'mapped prediction')
            with np.load(saved) as x:
                base = {k: x[k] for k in ('risk', 'site', 'point', 'reply', 'without')}
            restored = {k: np.empty_like(v) for k, v in base.items()}
            groups = [name] + ([RESET[name]] if name in RESET else [])
            edits = {k: [] for k in groups}
            seen = np.zeros(39, int)
            replay, delta, drift, err = 0., 0., 0., 0.
            for fold, links in enumerate(maps):
                net, test = checkpoint(trained, train, prefix, seed, mode, fold, device)
                seen[test] += 1
                obs = (*common, *links)
                image = bank[test]
                old = read(net, image, tuple(z[test] for z in obs))
                for key, x in old.items():
                    replay = max(replay, float(np.abs(x.cpu().numpy()-base[key][test]).max()))
                for arm in groups:
                    if arm != name:
                        obs = (*common, *reset_address(*links))
                        new = read(net, image, tuple(z[test] for z in obs))
                        delta = max(delta, float((old['without']-new['without']).abs().max().item()))
                        for key, x in new.items():
                            restored[key][test] = x.cpu().numpy()
                    data = base if arm == name else restored
                    rows, gap, error = paired_rows(net, f'{arm}_{seed}', cases, fold, bank,
                                                   obs, data['risk'], data['site'])
                    edits[arm].extend(rows)
                    drift, err = max(drift, gap), max(err, error)
            f.check((seen == 1).all() and replay < 1.e-5 and delta < 1.e-6,
                    'frozen predictions or background changed')
            for arm in groups:
                report[f'{arm}_{seed}'] = dict(full_replay=replay, background_delta=delta,
                                               replay_error=drift, decomposition_error=err,
                                               **contrast(edits[arm]))
                complete.extend(edits[arm])
            if name in RESET:
                f.write(out, f'{RESET[name]}_{seed}', restored, files)
                for k, v in restored.items():
                    if k not in avg:
                        avg[k] = v.astype(np.float64)
                    else:
                        avg[k] += v
            print(prefix, replay, delta, drift, err, flush=True)
        if name in RESET:
            f.write(out, RESET[name], {k: (v/len(f.SEEDS)).astype(np.float32)
                                       for k, v in avg.items()}, files)
    private_csv(out/'interventions.csv', complete)
    files['interventions.csv'] = f.sha(out/'interventions.csv')
    result = dict(train=f.sha(trained/'done.json'), mapper=f.sha(mapper/'done.json'),
                  capture=train['capture'], target=train['target'], results=report, files=files,
                  peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
