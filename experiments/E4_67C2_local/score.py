"""After sealing all scores, join the independent pixel checks and native labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.geometry import check, addresses
from experiments.E4_67C2_local.run import sha, read, query


def compare(rows, methods):
    groups = sorted({r['group'] for r in rows})
    mat = np.asarray([[np.mean([r['value'][m] for r in rows if r['group'] == g])
                       for m in methods] for g in groups], float)
    result = dict(n=len(rows), groups=len(groups), by_method={})
    if not groups:
        return result
    check(np.isfinite(mat).all(), 'metrics')
    for j, m in enumerate(methods):
        d = mat[:, methods.index('CP')]-mat[:, j]
        loo = (d.sum()-d)/(len(d)-1) if len(d) > 1 else None
        result['by_method'][m] = dict(total=float(sum(r['value'][m] for r in rows)),
            macro=float(mat[:, j].mean()), cp_delta=float(d.mean()),
            positive=int((d > 0).sum()), negative=int((d < 0).sum()),
            leave=None if loo is None else [float(loo.min()), float(loo.max())])
    return result


def rank(a, b):
    return 1. if a > b else (.5 if a == b else 0.)


def score(out, geom, pred):
    index = json.loads((pred/'index.json').read_bytes())
    check((pred/'exit').read_text().strip() == '0' and
          sha(geom/'index.json') == index['inputs'][1], 'sealed upstream')
    gi = json.loads((geom/'index.json').read_bytes())
    methods = index['methods']+['measured']
    check(set(index['predictions']) == {i for i in gi if gi[i]['split'] == 'dev'}, 'complete')
    records = []
    f1 = defaultdict(list)
    metrics = defaultdict(list)
    counts = defaultdict(Counter)
    for i, h in index['predictions'].items():
        r = gi[i]
        g = r['group']
        data = read(pred, i+'.npz', h)
        obs = read(geom, i+'.npz', r['sha'])
        truth = read(geom, i+'.eval.npz', r['evaluation'])
        weights, _ = addresses(obs['K'], obs['poses'], obs['moves'])
        hist, labels = truth['hist'], truth['labels'].tolist()
        data['measured'] = hist
        def add(metric, fn):
            metrics[metric].append(dict(group=g, value={m: float(fn(m)) for m in methods}))
        score, loc = {}, {}
        for m in methods:
            s, l = query(data[m], weights)
            if m != 'measured':
                check(np.array_equal(s, data[m+'_score']) and np.array_equal(l, data[m+'_loc']),
                      'replay')
            score[m], loc[m] = s.tolist(), l.tolist()
        add('hist_loss', lambda m: ((data[m]-hist)**2).sum(1).mean())
        if int(truth['f1']) >= 0:
            f1[int(truth['f1'])].append((g, labels[0], score))
        for a in range(34):
            name = labels[a] if a != 1 else 'STOP'
            pts = truth['count'][a]
            any_hit = bool(pts.any())
            projected = bool(weights[a].any())
            hit = {m: int(pts[loc[m][a]]) if loc[m][a] >= 0 else 0 for m in methods}
            c = counts[name]
            c.update(dict(n=1, supported=int(any_hit), no_projection=int(not projected),
                          support_no_projection=int(any_hit and not projected),
                          cp_no_address=int(loc['CP'][a] < 0)))
            add(name, lambda m: hit[m] > 0)
            if any_hit:
                add(name+'_supported', lambda m: hit[m] > 0)
            records.append(dict(i=i, group=g, a=a, truth=name, projected=projected,
                                total=int(pts.sum()), points=hit,
                                address={m: loc[m][a] for m in methods},
                                score={m: score[m][a] for m in methods}))
        for a in range(6, 20):
            b = a+14
            if {labels[a], labels[b]} != {'BLOCK', 'FREE'}:
                continue
            if labels[b] == 'BLOCK':
                a, b = b, a
            pts = truth['unique'][a-6]
            add('mirror_rank', lambda m: rank(score[m][a], score[m][b]))
            add('mirror_tie', lambda m: score[m][a] == score[m][b])
            add('mirror_same', lambda m: loc[m][a] >= 0 and loc[m][a] == loc[m][b])
            add('mirror_both', lambda m: min(loc[m][a], loc[m][b]) >= 0)
            add('mirror_exclusive', lambda m: loc[m][a] >= 0 and pts[loc[m][a]] > 0)
            add('mirror_strict', lambda m: min(loc[m][a], loc[m][b]) >= 0 and
                loc[m][a] != loc[m][b] and pts[loc[m][a]] > 0 and score[m][a] > score[m][b])
            counts['mirror'].update(dict(n=1, exclusive_available=int(pts.any()),
                                         block_first=int(a < 20)))
    check(len(f1) == 4, 'F1 dev')
    for pair in f1.values():
        (g, a, u), (other, b, v) = sorted(pair, key=lambda x: x[1])
        check(g == other and a == 'BLOCK' and b == 'FREE', 'F1 pair')
        add('F1', lambda m: rank(u[m][0], v[m][0]))
        add('F1_margin', lambda m: u[m][0]-v[m][0])
    with (out/'private.jsonl').open('x') as f:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=f)
    (out/'metrics.json').write_text(json.dumps(metrics, allow_nan=False))
    report = dict(train_cells=index['train_cells'], dev_cells=index['dev_cells'],
                  train_groups=index['train_groups'], counts=counts,
                  metrics={k: compare(v, methods) for k, v in metrics.items()})
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(len(records), counts)


if __name__ == '__main__':
    score(*map(Path, sys.argv[1:]))
