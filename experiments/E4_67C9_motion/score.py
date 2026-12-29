"""Independent scoring process. No model import or model selection."""
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from scipy.special import expit

from .metrics import evaluate
from .physical import verify_input
from .prepare import save, sha
from wms.safemove import require
from wms.smb import Development
from wms.smb_counterfactual import action_order
from wms.smb_evaluation import references


def read_scores(folder, info, stage):
    require((folder/'exit').read_text().strip() == '0', 'fit exit')
    m = json.loads((folder/'done.json').read_bytes())
    p = folder/'scores.npz'
    require(m['source'] == info and m['stage'] == stage and sha(p) == m['scores']
            and sha(folder/'weights.npz') == m['weights'], 'prediction identity')
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def dispatch(d, prep):
    refs = references(d, 'counterfactual')
    index = json.loads((prep/'private.json').read_bytes())
    lookup = {}
    for j in range(90):
        row = index[f'{j+231:03d}']
        require(row['split'] == 'dev' and sorted(row['order']) == list(range(34)), 'permutation')
        lookup[row['trial']] = j, row['order']
    require(set(lookup) == set(refs) and len(refs) == 90, 'dev coverage')
    groups = defaultdict(list)
    for row in d.roster('counterfactual'):
        groups[row['group']].append(row)
    idx, labels, gates, scenes = [], [], [], []
    for g, rows in groups.items():
        scenes.append(rows[0]['scene'])
        require(len(rows) == 3 and len({r['scene'] for r in rows}) == 1, 'triad')
        for r in rows:
            key = r['trial']
            j, ordered = lookup[key]
            serving = action_order(g)
            # For each raw action find its column in the canonical input.
            idx.append(j*34+np.argsort([serving[i] for i in ordered]))
            table = [refs[key][i] for i in np.argsort(serving)]
            labels.append([{'FREE': 0, 'BLOCK': 1, 'CONTACT': 2}[x['status']] for x in table])
            gates.append([x['static_safe'] for x in table])
    ix, y, gate = [np.reshape(v, (30, 3, 34)) for v in (idx, labels, gates)]
    require(len(np.unique(ix)) == 3060 and len(set(scenes)) == 22, 'role identity')
    require(np.sum(y == 1) == 240 and np.sum(y == 2) == 11 and (~gate).sum() == 12,
            'outcome counts')
    return ix, y, gate, scenes


def absolute(s, y, gate, margin):
    stop = np.broadcast_to(np.arange(y.shape[-1]) == 1, y.shape)
    valid = np.isfinite(s)
    warn = s > 0 if margin else s >= 0
    def counts(mask):
        return dict(n=int(mask.sum()), alarm=int(np.sum(mask & warn & valid)),
                    quiet=int(np.sum(mask & ~warn & valid)), unknown=int(np.sum(mask & ~valid)))
    r = dict(dynamic=counts((y == 1) & gate & ~stop), navigation=counts(~gate & ~stop),
             free=counts((y == 0) & ~stop), contact=counts((y == 2) & ~stop),
             stop_block=counts(stop & (y == 1)), stop_contact=counts(stop & (y == 2)),
             stop_free=counts(stop & (y == 0)))
    require(sum(x['n'] for x in r.values()) == y.size, 'all statuses')
    if not margin:
        require(valid.all(), 'missing estimate')
        mask = (~stop) & gate & (y != 2)
        r['dynamic_brier'] = float(((expit(s[mask])-y[mask])**2).mean())
        r['brier_n'] = int(mask.sum())
    return r


def paired(left, right):
    x, y = [x['main']['by_scene'] for x in (left, right)]
    require([r['scene'] for r in x] == [r['scene'] for r in y] and len(x) == 20, 'pairing')
    rng = np.random.default_rng(90453)
    samples = rng.integers(len(x), size=(10000, len(x)))
    result = {}
    for key in ('primary', 'four_correct'):
        d = np.array([a[key]-b[key] for a, b in zip(x, y)])
        leave = (d.sum()-d)/(len(d)-1)
        result[key] = dict(delta=float(d.mean()), ci=np.quantile(d[samples].mean(axis=1),
                           [.025, .975]).tolist(), leave=[float(leave.min()), float(leave.max())],
                           improved=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()))
    return result


def main(data, prep, out, folders):
    info = verify_input(prep)
    require(len(folders) in (1, 2), 'number of stages')
    scores = read_scores(folders[0], info, 'A')
    if len(folders) == 2:
        scores.update(read_scores(folders[1], info, 'B'))
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    report = {}
    for name, values in scores.items():
        s = values.ravel()[ix]
        if name in ('actions', 'last'):
            require(np.max(np.ptp(s, axis=1)) < 1e-9, 'same frame drift')
        margin = name in ('velocity', 'accel')
        result = evaluate(s, y, gate, scenes, margin=margin)
        actual = [result[k]['n']['pairs'] for k in
                  ('main', 'a0', 'reverse', 'reverse_a0_free', 'reverse_mirror', 'a0_reverse')]
        require(actual == [59, 56, 8, 3, 4, 7], 'independent structural census')
        result['absolute'] = absolute(s, y, gate, margin)
        report[name] = result
    names = ('local',) if len(folders) == 1 else ('H_local', 'H_side')
    pairs = {f'{a}-{b}': paired(report[a], report[b])
             for a in names for b in report if b != a}
    save(out/'analysis.json', report)
    save(out/'contrasts.json', pairs)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in folders],
                               analysis=sha(out/'analysis.json'), contrasts=sha(out/'contrasts.json')))
    print('verified', len(report), 'methods', len(pairs), 'contrasts')


if __name__ == '__main__':
    data, prep, out, *folders = map(Path, sys.argv[1:])
    main(data, prep, out, folders)
