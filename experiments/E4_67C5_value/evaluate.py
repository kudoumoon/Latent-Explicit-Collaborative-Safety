"""Cross-fitted review value for all histories. Oracle columns are evaluation only."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.panel import check, sha, EVENTS
from experiments.E4_67C4_safety.witness import decide

GEO = 'abffa07eafb3936a3f78e0f7953d5c1fe68eb5a1ce5cebfb5ec8d7c67ffd10aa'
H = ('within', 'update', 'direct')
SETS = {'E': ('E',), 'R': ('E', 'RGB'), 'EH': ('E', *H),
        'RH': ('E', 'RGB', *H), 'RV': ('E', 'RGB', 'vae'),
        'R_within': ('E', 'RGB', 'within'), 'R_update': ('E', 'RGB', 'update'),
        'R_direct': ('E', 'RGB', 'direct'), 'H': H}


def gain(q, labels):
    return np.array([sum(y == 'PENETRATION' and prev['decision'] == 'PASS' and c > 0
                         for y, prev, c in zip(yy, arm, tile['count'], strict=True))
                     for yy, arm, tile in zip(labels['truth'], q, labels['tiles'], strict=True)])


def ridge(x, y, test):
    mu, sd = x.mean(0), x.std(0)
    keep = x.max(0) != x.min(0)
    norm = (x[:, keep]-mu[keep])/sd[keep]
    beta = np.linalg.solve(norm.T @ norm+np.eye(norm.shape[1]), norm.T @ (y-y.mean()))
    result = (test[..., keep]-mu[keep])/sd[keep] @ beta+y.mean()
    return result, dict(index=np.flatnonzero(keep).tolist(), mean=mu[keep].tolist(),
                        std=sd[keep].tolist(), beta=beta.tolist(), bias=float(y.mean()))


def fit(features, signals, truth, fold):
    arrays = {k: np.array([v[k] for v in features]) for k in ('E', 'RGB')}
    arrays.update({k: np.array([v[k] for v in signals]) for k in (*H, 'vae')})
    check(all(x.shape[:2] == truth.shape and np.isfinite(x).all() for x in arrays.values()), 'x')
    scores = {k: np.full(truth.shape, np.nan) for k in (*SETS, 'wrong')}
    weights = {}
    for f in range(6):
        test = fold == f
        train = ~test
        check(test.sum() == 28 and train.sum() == 140, 'fold')
        weights[f] = {}
        for key, names in SETS.items():
            x = np.concatenate([arrays[m] for m in names], axis=2)
            xx, yy = x[train].reshape(-1, x.shape[2]), truth[train].ravel()
            scores[key][test], weights[f][key] = ridge(xx, yy, x[test])
            if key == 'RH':
                wrong = np.concatenate([arrays[m][test, ::-1] if m in H else arrays[m][test]
                                        for m in names], axis=2)
                scores['wrong'][test], _ = ridge(xx, yy, wrong)
    check(all(np.isfinite(v).all() for v in scores.values()), 'out of fold')
    return scores, weights


def assess(q, y, pick):
    decisions = decide(q, y['tiles'], pick)
    out = Counter(tiles=len(pick))
    for s in range(2):
        for j, label in enumerate(y['truth'][s]):
            old = q[s][j]['decision']
            new = decisions[s][j]
            out[label+'_'+new] += 1
            if label == 'PENETRATION' and old == 'PASS' and new == 'REJECT':
                out['fixed'] += 1
    return dict(out)


def summarize(rows):
    counts = {}
    for method in rows[0]['results']:
        z = Counter()
        for row in rows:
            z.update(row['results'][method])
        counts[method] = dict(z)
    counts['random'] = {k: (counts['first'].get(k, 0)+counts['second'].get(k, 0))/2
                        for k in sorted(set(counts['first']) | set(counts['second']))}
    return counts


def closed(folder, name):
    ix = json.loads((folder/'index.json').read_bytes())
    p = folder/(name+'.json')
    check(sha(p) == ix[name], 'sealed array')
    return json.loads(p.read_bytes())


def main(out, geo, reps):
    check(sha(geo/'index.json') == GEO, 'panel')
    data, signals = closed(geo, 'features'), closed(reps, 'signals')
    labels = closed(geo, 'labels')
    check(len(data) == len(signals) == len(labels) == 168 and all(
        (v['group'], v['event']) == (i//7, EVENTS[i % 7]) for i, v in enumerate(labels)), 'ids')
    y = np.stack([gain(r['query'], v) for r, v in zip(data, labels, strict=True)])
    fold = np.arange(len(data))//28
    start = time.monotonic()
    pred, weights = fit(data, signals, y, fold)
    elapsed = time.monotonic()-start
    (out/'model.json').write_text(json.dumps(weights, allow_nan=False))
    score = [{m: a[i].tolist() for m, a in pred.items()} for i in range(len(data))]
    (out/'predictions.json').write_text(json.dumps(score, allow_nan=False))
    output = []
    for i, r in enumerate(data):
        simple = {k: [v[k] for v in r['simple']] for k in r['simple'][0]}
        simple['joint'] = [v[1] for v in signals[i]['within']]
        picks = {k: [int(np.argmax(a))] for k, a in dict(score[i], **simple).items()}
        picks.update(original=[], both=[0, 1], first=[0], second=[1], oracle=[int(y[i].argmax())])
        results = {m: assess(r['query'], labels[i], p) for m, p in picks.items()}
        output.append(dict(group=i//7, event=EVENTS[i % 7], gain=y[i].tolist(),
                           picks=picks, results=results))
    (out/'private.json').write_text(json.dumps(output))
    table = dict(total=summarize(output))
    for f in range(6):
        table[f'fold{f}'] = summarize(output[f*28:(f+1)*28])
    for event in ('static', 'move', 'color', 'remove'):
        table[event] = summarize([v for v in output if v['event'].startswith(event)])
    for j, name in enumerate(('equal', 'mixed')):
        table[name] = summarize([v for v in output if (v['group'] % 4)//2 == j])
    info = dict(metrics=table, opportunities=int((y.max(1) > 0).sum()),
                unequal=int((y[:, 0] != y[:, 1]).sum()), double=int((y.min(1) > 0).sum()),
                ties={m: int((a[:, 0] == a[:, 1]).sum()) for m, a in pred.items()},
                mean_geometry_seconds=float(np.mean([v['seconds'] for v in data])),
                fit_seconds=elapsed, count_mse={k: float(np.mean((v-y)**2)) for k, v in pred.items()},
                folds=fold.tolist(), prediction=sha(out/'predictions.json'))
    (out/'summary.json').write_text(json.dumps(info, allow_nan=False))
    print('all', len(output), 'opportunities', info['opportunities'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
