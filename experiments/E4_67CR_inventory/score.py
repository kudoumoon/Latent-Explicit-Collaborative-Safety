"""Group-balanced, fixed linear kernel inventory. All readouts, no model selection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights(groups):
    labels, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1./(len(labels)*n[inv])


def gram(x, train, w):
    x = x - w @ x[train]
    k = x @ x[train].T
    scale = w @ np.diag(k[train])
    check(scale > 0 and np.isfinite(k).all(), 'kernel variance')
    return k/scale


def ridge(k, y, train, w):
    mu = w @ y[train]
    a = k[train] + np.diag(.01/w)
    return mu + k @ np.linalg.solve(a, y[train]-mu)


def samples(rows, task):
    unique, keep = {}, []
    for r in rows:
        risk = task == 'risk'
        key = (r['key'], tuple(r['command']) if risk else ())
        value = [int(r['label'] == 'BLOCK')] if risk else r[task]
        if value is None or any(v is None for v in value):
            continue
        if key in unique:
            # Identical available inputs can have distinct physical outcomes.
            # Keep each distinct outcome once, grouped with the rest of the same history.
            if tuple(value) in unique[key]:
                continue
        unique.setdefault(key, set()).add(tuple(value))
        keep.append((r['index'], value))
    return np.array([p[0] for p in keep]), np.asarray([p[1] for p in keep], dtype=float)


def unit_means(x, g):
    return np.stack([x[g == u].mean(axis=0) for u in np.unique(g)])


def contrast(losses, group, ref, test):
    v = unit_means(losses[ref]-losses[test], group)
    d = dict(n=len(v), mean=float(v.mean()), wins=int((v > 0).sum()), ties=int((v == 0).sum()),
             losses=int((v < 0).sum()), effects=sorted(v.tolist()))
    if len(v) > 1:
        loo = (v.sum()-v)/(len(v)-1)
        d['leave_one_out'] = [float(loo.min()), float(loo.max())]
    if len(v) >= 10:
        b = np.random.default_rng(453).choice(v, (10000, len(v))).mean(1)
        d['interval'] = np.quantile(b, [.025, .975]).tolist()
    return d


def evaluate(task, rows, raw, out):
    ids, y = samples(rows, task)
    rec = [rows[i] for i in ids]
    train = np.array([r['split'] == 'train' for r in rec])
    dev = ~train
    g = np.array([r['group'] for r in rec])
    check(set(g[train]).isdisjoint(set(g[dev])) and train.any() and dev.any(), 'split')
    w = weights(g[train])
    risk = task == 'risk'
    motion = task in ('origin', 'forward')
    shared = ['command'] if risk else []
    baseline = shared + ['rgb0', 'rgb1', 'vae'] + ([] if motion else ['cam'])
    kernels = {k: gram(x[ids], train, w) for k, x in raw.items()
               if (k != 'command' or risk) and (k != 'cam' or not motion)}
    models = {'base': baseline, 'rgb': shared+['rgb0', 'rgb1']}
    for k in kernels:
        if k not in shared:
            models[k] = shared+[k]
        if k not in baseline:
            models['base+'+k] = baseline+[k]
    if risk:
        models['command'] = shared
    models['base+both'] = baseline + ['15_hidden', '33_hidden']
    pred = {'constant': np.broadcast_to(w @ y[train], y.shape)}
    for name, keys in models.items():
        k = np.mean([kernels[v] for v in keys], axis=0)
        pred[name] = ridge(k, y, train, w)
    losses, scores = {}, {}
    for key, p in pred.items():
        check(np.isfinite(p).all(), 'predictions')
        z = np.clip(p, 0, 1) if risk else p
        err = ((z-y)**2).mean(1)
        losses[key] = err[dev]
        scores[key] = float(unit_means(err[dev], g[dev]).mean())
    contrasts = {'base_vs_b33': ('base', 'base+33_hidden'),
                 'base_vs_b15': ('base', 'base+15_hidden'),
                 'b33_vs_both': ('base+33_hidden', 'base+both'),
                 'vae_vs_b33': ('vae', '33_hidden')}
    for layer in (15, 33):
        for branch in ('plain', 'prope'):
            tag = f'{layer}_{branch}'
            contrasts[tag] = ('base+'+tag+'_shift_av', 'base+'+tag+'_history_av')
    gains = {k: contrast(losses, g[dev], *v) for k, v in contrasts.items()}
    result = dict(calls=[int(train.sum()), int(dev.sum())],
                  groups=[len(set(g[train])), len(set(g[dev]))],
                  scores=scores, differences=gains)
    eligible = [r for r in rows if task != 'early' or r['n'] > 13]
    missing = [] if risk else [r for r in eligible if r[task] is None or None in r[task]]
    same = Counter((r['key'], tuple(r['command']) if risk else ()) for r in rec)
    result['scope'] = dict(eligible=len(eligible), undefined=len(missing),
                           kept=len(rec), identical_removed=len(eligible)-len(missing)-len(rec),
                           distinct_keys=len(same), conflicting_keys=sum(v > 1 for v in same.values()))
    if risk:
        result['labels'] = [dict(Counter(r['label'] for r, flag in zip(rec, m) if flag))
                            for m in (train, dev)]
        pairs = []
        for j in sorted(set(r['f1'] for r in rec if r['f1'] is not None and r['split'] == 'dev')):
            a = [i for i, r in enumerate(rec) if r['f1'] == j]
            check(len(a) == 2 and all(dev[a]) and len(set(g[a])) == 1 and
                  {rec[i]['label'] for i in a} == {'BLOCK', 'FREE'} and
                  np.array_equal(raw['command'][ids[a[0]]], raw['command'][ids[a[1]]]), 'F1')
            pairs.append(sorted(a, key=lambda i: -y[i, 0]))
        check(len(pairs) == 4, 'complete dev pairs')
        result['direction'] = {k: [int(np.sign(p[a, 0]-p[b, 0])) for a, b in pairs]
                               for k, p in pred.items()}
        result['label_scores'] = {}
        for lab in ('BLOCK', 'FREE', 'CONTACT'):
            mask = np.array([r['label'] == lab for r in rec])[dev]
            result['label_scores'][lab] = {k: float(unit_means(e[mask], g[dev][mask]).mean())
                                           for k, e in losses.items()} if mask.any() else None
    with (out/(task+'.npz')).open('xb') as f:
        np.savez(f, indices=ids, groups=g, train=train, target=y, **pred)
    return result


def main(out, features, targets, fp, tp):
    for path in (features, targets):
        check((path/'exit').read_text().strip() == '0', 'source exit')
    check(sha(features/'features.json') == fp and sha(targets/'targets.jsonl') == tp, 'receipts')
    desc = json.loads((features/'features.json').read_bytes())
    rows = [json.loads(l) for l in (targets/'targets.jsonl').read_text().splitlines()]
    check(len(rows) == len(desc) == 125, 'count')
    raw = {k: np.asarray([r[k] for r in rows], dtype=float)
           for k in ('rgb0', 'rgb1', 'command', 'cam')}
    data = {}
    for i, r in enumerate(rows):
        src = features/f'{i:03d}.npz'
        meta = desc[str(i)]
        check(i == r['index'] and meta['source'] == r['source'] and
              meta['slots']*4 == r['n']+3 and meta['sha'] == sha(src), 'binding')
        with np.load(src, allow_pickle=False) as f:
            check(len(f.files) == meta['features'] == 44, 'features')
            for name in f.files:
                data.setdefault(name, []).append(f[name])
    raw.update({k: np.stack(v) for k, v in data.items()})
    summary = dict(calls=len(rows), max_error=max(max(r['av']) for r in desc.values()),
                   sources=len(data), distinct_inputs=len({r['key'] for r in rows}))
    for task in ('early', 'first', 'now', 'origin', 'forward', 'risk'):
        summary[task] = evaluate(task, rows, raw, out)
        print(task, summary[task]['calls'], summary[task]['groups'], flush=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    folder, f, t, fp, tp = sys.argv[1:]
    main(Path(folder), Path(f), Path(t), fp, tp)
