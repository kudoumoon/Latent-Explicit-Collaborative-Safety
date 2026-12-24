"""Evaluate sealed predictions and all denominators. One vote per group."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, read, sha
from experiments.E4_67C3_views.model import inputs
from experiments.E4_67C4_safety.head import FIT, HELD
from experiments.E4_67C4A_audit.run import MIRRORS

SOURCE = tuple(m for m in FIT if m != 'command')+('uniform', 'H', 'CG')


def rank(x, y):
    return float(x > y)+.5*(x == y)


def summary(rows):
    if not rows:
        return dict(n=0, groups=0, methods={})
    methods = list(rows[0]['values'])
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['g']].append([r['values'][m] for m in methods])
    matrix = np.stack([np.mean(v, axis=0) for v in grouped.values()])
    table = dict(n=len(rows), groups=len(grouped), methods={})
    for j, m in enumerate(methods):
        key = 'joint_hold' if m == 'risk_hold' else 'joint'
        d = matrix[:, methods.index(key)]-matrix[:, j]
        lo = (d.sum()-d)/(len(d)-1) if len(d) > 1 else None
        table['methods'][m] = dict(total=sum(r['values'][m] for r in rows),
             macro=float(matrix[:, j].mean()), delta=float(d.mean()), up=int((d > 0).sum()),
             down=int((d < 0).sum()), leave=None if lo is None else [float(lo.min()), float(lo.max())])
    return table


def comparison(a, b, support, mask, s):
    x = support[a] & ~support[b]
    y = support[b] & ~support[a]
    shared = mask[a] & mask[b]
    left, right = x & shared, y & shared
    if not left.any() or not right.any():
        return None
    return .5*(rank(s[a, left].max(), s[a, right].max())+
               rank(s[b, right].max(), s[b, left].max()))


def main(out, feat, geom, fit, job):
    fi, gi, pi, _, dev = inputs(feat, geom, fit)
    pin = json.loads((job/'index.json').read_bytes())
    check((job/'exit').read_text().strip() == '0' and set(pin['predictions']) == set(dev)
          and pin['model'] == sha(job/'fitted.npz') and tuple(pin['names']) == FIT, 'seals')
    rows = defaultdict(list)
    for key in ('both_visible', 'common_visible', 'competing', 'rank_hold', 'alarm_contact'):
        rows[key]
    records = []
    for i in dev:
        p = read(job, i+'.npz', pin['predictions'][i])
        c2 = read(fit, i+'.npz', pi['predictions'][i])
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        mask = p['mask']
        labels = y['labels']
        support = y['count'] > 0
        score = {m: p[m+'_source'] for m in SOURCE[:-3]}
        pos = {m: np.where(mask.any(1), s.argmax(1), -1) for m, s in score.items()}
        pos.update({m: c2[m+'_loc'] for m in SOURCE[-3:]})
        hits = {m: (j >= 0) & support[np.arange(34), j] for m, j in pos.items()}
        def add(name, a, methods, fun):
            rows[name].append(dict(i=i, g=gi[i]['group'], a=a,
                                   values={m: float(fun(m)) for m in methods}))
        def risk(name, a, fun):
            add(name, a, FIT, fun)
        def loc(name, a, fun):
            add(name, a, SOURCE, fun)
        for a in range(34):
            if a == 1:
                continue
            label = str(labels[a])
            z = label == 'BLOCK'
            prob = {m: float(np.exp(-np.logaddexp(0., -p[m][a]))) for m in FIT}
            records.append(dict(i=i, group=gi[i]['group'], a=a, label=label, probability=prob,
                        loc={m: int(v[a]) for m, v in pos.items()},
                        points={m: int(y['count'][a, v[a]]) if v[a] >= 0 else 0 for m, v in pos.items()}))
            risk('brier', a, lambda m: (prob[m]-z)**2)
            risk('brier_'+label.lower(), a, lambda m: (prob[m]-z)**2)
            risk('alarm_'+label.lower(), a, lambda m: prob[m] >= .5)
            if z:
                loc('top', a, lambda m: hits[m][a])
                if support[a].any():
                    loc('supported', a, lambda m: hits[m][a])
                if (support[a] & mask[a]).any():
                    loc('reachable', a, lambda m: hits[m][a])
                add('miss_hit', a, SOURCE[:-3], lambda m: hits[m][a] and p[m][a] < 0)
                if a in HELD:
                    loc('top_hold', a, lambda m: hits[m][a])
                for m in SOURCE[:-3]:
                    check(mask[a, pos[m][a]], 'invalid source')
        for a, b in MIRRORS:
            if {labels[a], labels[b]} == {'BLOCK', 'FREE'}:
                if labels[b] == 'BLOCK':
                    a, b = b, a
                for tag in ('rank', 'rank_hold' if a in HELD else 'rank_remaining'):
                    risk(tag, a, lambda m: rank(p[m][a], p[m][b]))
                risk('ties', a, lambda m: p[m][a] == p[m][b])
                loc('rank_hit', a, lambda m: hits[m][a])
                add('strict', a, SOURCE[:-3], lambda m: p[m][a] > p[m][b] and
                    hits[m][a] and pos[m][a] != pos[m][b] and y['unique'][a-6, pos[m][a]] > 0)
            if labels[a] != 'BLOCK' or labels[b] != 'BLOCK':
                continue
            x = support[a] & ~support[b]
            v = support[b] & ~support[a]
            if not (x.any() and v.any()):
                continue
            def exclusive(m):
                u, w = pos[m][a], pos[m][b]
                return u >= 0 and w >= 0 and x[u] and v[w]
            loc('exclusive', a, exclusive)
            loc('both_any', a, lambda m: hits[m][a] and hits[m][b])
            if (support[a] & support[b]).any():
                loc('competing', a, exclusive)
            if (x & mask[a]).any() and (v & mask[b]).any():
                loc('both_visible', a, exclusive)
            if comparison(a, b, support, mask, score['joint']) is not None:
                add('common_visible', a, list(score),
                    lambda m: comparison(a, b, support, mask, score[m]))
    s = {k: summary(v) for k, v in rows.items()}
    check(len(records) == 759 and all(s[k]['n'] == n for k, n in
          dict(top=139, supported=105, rank=55, exclusive=23, competing=5, alarm_contact=3).items()),
          'panel replay')
    check(s['top']['methods']['H']['total'] == 86 and
          s['top']['methods']['CG']['total'] == 87, 'C2 baselines')
    (out/'pairs.json').write_text(json.dumps(rows, allow_nan=False))
    with (out/'private.jsonl').open('x') as f:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=f)
    (out/'summary.json').write_text(json.dumps(dict(counts=pin['counts'], stop=len(dev),
                                                  metrics=s), allow_nan=False, indent=2)+'\n')
    print('verified', len(records), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
