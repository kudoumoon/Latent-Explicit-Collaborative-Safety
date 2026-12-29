"""Post hoc, scorer-only paired swaps at physically aligned decision pixels."""
import csv
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .learn import SEEDS, N, arrays, check, fold_ids, hidden, sha
from .model import Relation, correction, geometry
from .score import equal_alt
from .targets import Pack


def sites(pack, sample, key):
    with pack.member(sample + '/scoring/relations/' + key + '.npz') as f, np.load(f) as z:
        ix = (z['txy'][:, 0] == 48) & ((z['source_flags'] & 2) != 0)
        xy = z['txy'][ix, 1:].astype(np.int64)
        u = z['synced_min_m'][ix]
        v = (z['motion_speed_bound_m_s'][ix, None]
             + np.linalg.norm(z['velocity_xy_m_s'], axis=1)[None])
        info = np.column_stack((xy, z['depth_m'][ix], z['part_local_m'][ix],
                                z['at_decision_m'][ix]))
    return info, xy[:, 1]//12*52+xy[:, 0]//12, u, u - v/3840 - .000006


def match(real, clear, energy, bias, valid):
    """Greedy equal-size subset, short calipers fixed before the replay."""
    i, j = np.where((np.abs(bias[real, None]-bias[clear]) <= .5)
                    & (valid[real, None] == valid[clear])
                    & (energy[real, None] <= 2 * energy[clear])
                    & (energy[clear] <= 2 * energy[real, None]))
    a, b = real[i], clear[j]
    cost = np.abs(bias[a]-bias[b]) + np.abs(np.log((energy[a]+1e-12)/(energy[b]+1e-12)))
    left, right = [], []
    for k in np.argsort(cost, kind='stable'):
        if a[k] not in left and b[k] not in right:
            left.append(a[k])
            right.append(b[k])
    return np.array(left, int), np.array(right, int)


def samples(pack, y, action, features, bank):
    for g in range(13):
        name = f'Sample_{g+1:06d}'
        routes = pack.read(name+'/metadata/lineage.json')['histories']
        pts = [sites(pack, name, r['history_key']) for r in routes]
        for i, j in permutations(range(3), 2):
            h, k = g*3+i, g*3+j
            info, patch, u, lo = pts[i]
            other, _, _, lower = pts[j]
            check(np.max(np.abs(info-other)) < 1.e-6, 'physical point identity')
            acts = np.flatnonzero(y[h] & ~y[k])
            if not len(acts):
                continue
            e = (bank[h]-bank[k]).square().mean((0, 2)).cpu().numpy()
            for d in acts:
                stable = [int(b if a == d else a) for a, b in equal_alt(action[h])
                          if d in (a, b) and y[h, b if a == d else a] == y[k, b if a == d else a]]
                a = np.unique(patch[(u[:, d] < -.001) & (lower[:, d] > .001)])
                unsafe = np.unique(patch[(lo[:, d] <= .001) | (lower[:, d] <= .001)])
                c = np.setdiff1d(patch, unsafe)
                bias = features[2][h, d, -N:].cpu().numpy()
                valid = features[0][h, -1, :, 6].cpu().numpy()
                left, right = match(a, c, e, bias, valid)
                check(len(a) > 0 and len(stable) <= 1, 'paired support')
                masks = dict(true=a, shifted=(a+780) % N)
                if len(left):
                    masks.update(matched=left, clear=right)
                yield g, h, k, int(d), stable, masks, e, bias, valid


def reduce_rows(rows):
    stats = {}
    for name in sorted({r['name'] for r in rows}):
        part = [r for r in rows if r['name'] == name]
        stats[name] = dict(n=len(part), positive=int(sum(r['effect'] > 0 for r in part)),
                           parents=len({r['parent'] for r in part}))
        for f in ('energy', 'penalty', 'valid', 'tiles', 'overlap', 'original', 'effect',
                  'delta_component', 'drop', 'rise', 'selectivity', 'stable_effect'):
            x = [r[f] for r in part if r[f] is not None]
            stats[name][f] = float(np.mean(x)) if x else None
        stats[name]['by_order'] = {}
        for label, subset in [('correct', [r for r in part if r['original'] > 0]),
                              ('tie', [r for r in part if r['original'] == 0]),
                              ('wrong', [r for r in part if r['original'] < 0])]:
            stats[name]['by_order'][label] = dict(
                n=len(subset), positive=int(sum(r['effect'] > 0 for r in subset)))
        stats[name]['groups'] = {}
        for g in sorted({r['parent'] for r in part}):
            sub = [r for r in part if r['parent'] == g]
            stats[name]['groups'][g] = dict(n=len(sub), effect=float(np.mean(
                [r['effect'] for r in sub])), positive=int(sum(r['effect'] > 0 for r in sub)))
    for a, b in [('true', 'shifted'), ('matched', 'clear')]:
        out = stats[a+'_vs_'+b] = {}
        pairs = defaultdict(dict)
        for r in rows:
            pairs[r['parent'], r['h'], r['k'], r['d']][r['name']] = r
        for key in ('effect', 'selectivity'):
            by = defaultdict(list)
            for (g, *_), p in pairs.items():
                if a in p and p[a][key] is not None:
                    by[g].append(p[a][key] - p[b][key])
            x = [v for z in by.values() for v in z]
            out[key] = dict(n=len(x), positive=int(sum(v > 0 for v in x)), parents={
                int(k): float(np.mean(v)) for k, v in by.items()})
    return stats


@torch.no_grad()
def run(out, root, prepared, capture, target, modeldir):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda')
    torch.set_num_threads(3)
    train = json.loads((modeldir/'done.json').read_bytes())
    check(train['capture'] == sha(capture/'done.json') and train['public'] ==
          sha(prepared/'public.npz') and train['target'] == sha(target), 'input pins')
    with np.load(prepared/'public.npz') as public, np.load(target) as t:
        y, action = t['y'], public['action']
        feats = geometry(*arrays(public, device))
    bank = hidden(capture, train['index'], device)
    cases = list(samples(Pack(root), y, action, feats, bank))
    check(len(cases) == 90, 'all flips')
    report = {}
    complete = []
    for mode in ('future', 'anchor'):
        for seed in SEEDS:
            prefix = f'{mode}_{seed}'
            saved = modeldir/(prefix+'.npz')
            check(sha(saved) == train['files'][saved.name], 'predictions')
            with np.load(saved) as x:
                p, s = x['risk'], x['site']
            rows = []
            max_error = 0.
            for fold in range(4):
                cp = modeldir/f'{prefix}_{fold}.pt'
                check(sha(cp) == train['files'][cp.name], 'checkpoint')
                state = torch.load(cp, weights_only=True, map_location='cpu')
                net = Relation(mode).to(device)
                net.load_state_dict(state['state'])
                net.eval()
                check(state['test'] == fold_ids(fold)[1].tolist(), 'fold')
                for g, h, k, d, stable, masks, e, bias, valid in cases:
                    if g % 4 != fold:
                        continue
                    ids = [h, k]
                    inputs = tuple(f[ids] for f in feats)
                    hh = bank[ids]
                    r, _, point = net(hh, inputs)
                    original = r.cpu().numpy().astype(float)
                    diff = original[0]-original[1]
                    max_error = max(max_error, float(np.abs(r.sigmoid().cpu().numpy()-p[ids]).max()))
                    delta = correction(point, inputs[2]).cpu().numpy().astype(float)
                    top = np.argsort(-s[h, d, 4].ravel(), kind='stable')[:4]
                    for name, address in {**masks, 'nominated': top}.items():
                        edited = hh.clone()
                        edited[:, :, address] = hh[:, :, address].flip(0)
                        rr, _, pp = net(edited, inputs)
                        after = rr.cpu().numpy().astype(float)
                        dc = delta-correction(pp, inputs[2]).cpu().numpy().astype(float)
                        effect = diff - (after[0]-after[1])
                        ctrl = float(effect[stable[0]]) if stable else None
                        rows.append(dict(model=prefix, parent=g+1, h=h, k=k, d=d, name=name,
                                         tiles=len(address), energy=float(e[address].mean()),
                                         valid=float(valid[address].mean()), penalty=float(bias[address].mean()),
                                         overlap=len(np.intersect1d(address, masks['true'])),
                                         original=diff[d], drop=original[0, d]-after[0, d],
                                         rise=after[1, d]-original[1, d], effect=effect[d],
                                         delta_component=dc[0, d]-dc[1, d] if mode == 'anchor' else None,
                                         stable_effect=ctrl, selectivity=None if not stable else effect[d]-ctrl))
            check(max_error < 1e-5, 'replay drift')
            report[prefix] = dict(replay_error=max_error, **reduce_rows(rows))
            complete.extend(rows)
            print(prefix, max_error, len(rows), flush=True)
    with (out/'interventions.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(complete[0]))
        writer.writeheader()
        writer.writerows(complete)
    with (out/'done.json').open('x') as f:
        json.dump(dict(results=report, private=sha(out/'interventions.csv'),
                       train=sha(modeldir/'done.json'), peak=torch.cuda.max_memory_allocated()),
                  f, allow_nan=False, indent=2)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
