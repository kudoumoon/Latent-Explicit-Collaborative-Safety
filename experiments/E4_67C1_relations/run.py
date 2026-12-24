"""E4.67-C1. Within-write prediction and group-held-out decomposition of stored signals."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67CR_inventory.score import (
    check, contrast, gram, ridge, samples, sha, unit_means, weights,
)

FP = 'e1525bf56e317352f5f5f032a383f3715114333945a4d13b7d4cccd87fb89177'
TP = 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
KEYS = dict(H='33_old_hidden', C='33_plain_out', P='33_prope_q', Q='33_plain_q',
            P15='15_prope_q', Last='33_hidden', Z='vae')
ORGANIZERS = ('C', 'CP', 'CG', 'interaction', 'wrongP', 'wrongH')


def load(folder, observations):
    check(sha(folder/'features.json') == FP and sha(observations/'targets.jsonl') == TP,
          'receipt')
    pins = json.loads((folder/'features.json').read_bytes())
    original = [json.loads(line) for line in (observations/'targets.jsonl').read_text().splitlines()]
    rows = [r for r in original if r['n'] in (29, 45)]
    check(len(original) == len(pins) == 125 and len(rows) == 85, 'panel')
    unique, pos, index, values = [], {}, [], {}
    for r in rows:
        i = r['index']
        path = folder/f'{i:03d}.npz'
        pin = pins[str(i)]
        check(sha(path) == pin['sha'] and pin['source'] == r['source']
              and r['n'] == pin['slots']*4-3, 'identity')
        with np.load(path, allow_pickle=False) as f:
            data = {key: f[name] for key, name in KEYS.items()}
        data.update(G=r['cam'], rgb0=r['rgb0'], rgb1=r['rgb1'])
        key = r['key']
        if key not in pos:
            pos[key] = len(unique)
            unique.append(r)
            for name, x in data.items():
                values.setdefault(name, []).append(x)
        j = pos[key]
        check(all(np.array_equal(x, values[name][j]) for name, x in data.items())
              and all(unique[j][k] == r[k] for k in ('split', 'group', 'n')), 'repeat drift')
        index.append(j)
    check(len(unique) == 82, 'distinct input count')
    raw = {k: np.asarray(v, dtype=float) for k, v in values.items()}
    check(all(np.isfinite(x).all() for x in raw.values()), 'finite')
    return rows, unique, np.array(index), raw


def wrong_order(group, length):
    order = np.arange(len(group))
    for n in np.unique(length):
        ids = np.flatnonzero(length == n)
        ids = ids[np.argsort(group[ids], kind='stable')]
        size = np.unique(group[ids], return_counts=True)[1].max()
        check(2*size <= len(ids), 'no length-matched group derangement')
        order[ids] = np.roll(ids, int(size))
    check(np.all(group[order] != group) and np.all(length[order] == length)
          and len(set(order)) == len(order), 'not disjoint')
    return order


def center(k, tr, w):
    average = k @ w
    grand = w @ average[tr]
    z = k-average[:, None]-average[tr][None, :]+grand
    scale = w @ np.diag(z[tr])
    check(scale > 0, 'product variance')
    return z/scale


def fit(raw, group, length, tr, te):
    check(not set(group[tr]) & set(group[te]), 'leak')
    w = weights(group[tr])
    h = raw['H']
    wrong = np.arange(len(group))
    wrong[tr] = np.flatnonzero(tr)[wrong_order(group[tr], length[tr])]
    k = {key: gram(x, tr, w) for key, x in raw.items() if key != 'H'}
    c, p = k['C'], k['P']
    cp = (c+p)/2
    mapping = dict(C=c, halfC=c/2, P=p, G=k['G'], CP=cp, CG=(c+k['G'])/2, Last=k['Last'],
                   CQ=(c+k['Q'])/2, CP15=(c+k['P15'])/2,
                   simple=(k['rgb0']+k['rgb1']+k['Z']+k['G'])/4,
                   interaction=(c+p+center(c*p, tr, w))/3,
                   wrongP=(c+gram(raw['P'][wrong], tr, w))/2, wrongH=cp)
    outputs = {'mean': np.broadcast_to(w @ h[tr], (int(te.sum()), h.shape[1]))}
    for name, matrix in mapping.items():
        if name not in ORGANIZERS and not np.all(tr | te):
            continue
        target = h[wrong] if name == 'wrongH' else h
        # Only training rows enter the fit. Reuse coefficients over all 8192 outputs.
        mean = w @ target[tr]
        coeff = np.linalg.solve((matrix[tr]+np.diag(.01/w)).T, matrix[te].T).T
        outputs[name] = mean + coeff @ (target[tr]-mean)
    return outputs


def split(rows):
    group = np.array([r['group'] for r in rows])
    train = np.array([r['split'] == 'train' for r in rows])
    check(not set(group[train]) & set(group[~train]), 'group leakage')
    return group, train


def directions(rows, dev):
    result = []
    for key in sorted({r['f1'] for i, r in enumerate(rows) if dev[i] and r['f1'] is not None}):
        match = [i for i, r in enumerate(rows) if dev[i] and r['f1'] == key]
        check(len(match) == 2 and len({rows[i]['group'] for i in match}) == 1
              and {rows[i]['label'] for i in match} == {'BLOCK', 'FREE'}
              and np.array_equal(*[rows[i]['command'] for i in match]), 'F1')
        result.append(sorted(match, key=lambda i: rows[i]['label'] != 'BLOCK'))
    check(len(result) == 4, 'F1 dev')
    return np.array(result).T


def relation(out, rows, raw):
    group, train = split(rows)
    length = np.array([r['n'] for r in rows])
    h = raw['H']
    dev = ~train
    preds = fit(raw, group, length, train, dev)
    check(all(np.isfinite(x).all() for x in preds.values()), 'map')
    errors = {k: np.square(x-h[dev]).mean(1) for k, x in preds.items()}
    means = {k: float(unit_means(x, group[dev]).mean()) for k, x in errors.items()}
    base = means['mean']
    check(base > 0, 'zero dev variance')
    scaled = {k: e/base for k, e in errors.items()}
    report = dict(train=int(train.sum()), dev=int(dev.sum()),
                  groups=[len(set(group[q])) for q in (train, dev)], mse=means,
                  normalized={k: v/base for k, v in means.items()},
                  gains={k: contrast(scaled, group[dev], k, 'CP') for k in scaled if k != 'CP'})
    report['by_length'] = {}
    for n in (29, 45):
        m = length[dev] == n
        gs = group[dev][m]
        report['by_length'][n] = dict(count=int(m.sum()), groups=len(set(gs)),
            mse={k: float(unit_means(v[m], gs).mean()) for k, v in errors.items()})
    a, b = directions([r for i, r in enumerate(rows) if dev[i]], dev[dev])
    delta = h[dev][a]-h[dev][b]
    report['f1'] = {}
    for k, y in preds.items():
        score = np.sum((y[a]-y[b])*delta, axis=1)/np.sum(delta**2, axis=1)
        report['f1'][k] = score.tolist()
    with (out/'relation.npz').open('xb') as f:
        np.savez(f, target=h[dev], groups=group[dev], **preds)
    parts = {k: np.full_like(h, np.nan) for k in ORGANIZERS}
    for k in parts:
        parts[k][dev] = preds[k]
    for u in np.unique(group[train]):
        mask = group == u
        held = fit(raw, group, length, train & ~mask, mask)
        for k in parts:
            parts[k][mask] = held[k]
    check(all(np.isfinite(x).all() for x in parts.values()), 'incomplete OOF')
    with (out/'predicted.npz').open('xb') as f:
        np.savez(f, groups=group, train=train, target=h, **parts)
    return parts, report


def downstream(out, task, rows, index, raw, parts):
    ids, y = samples(rows, task)
    mapping = {r['index']: i for i, r in enumerate(rows)}
    use = np.array([mapping[i] for i in ids])
    j = index[use]
    rec = [rows[i] for i in use]
    group, tr = split(rec)
    w = weights(group[tr])
    risk = task == 'risk'
    dev = ~tr
    inputs = {k: x[j] for k, x in raw.items() if k != 'G' or task != 'forward'}
    for k, estimate in parts.items():
        if k == 'CG' and task == 'forward':
            continue
        inputs['pred_'+k] = estimate[j]
        inputs['res_'+k] = raw['H'][j]-estimate[j]
    if risk:
        inputs['command'] = np.array([r['command'] for r in rec])
    kernels = {k: gram(x, tr, w) for k, x in inputs.items()}
    names = {k: [k] for k in kernels}
    names.update(raw_HCP=['H', 'C', 'P'], CP=['C', 'P'],
                 base=['rgb0', 'rgb1', 'Z']+([] if task == 'forward' else ['G']))
    for k in parts:
        if 'pred_'+k in kernels:
            names['split_'+k] = ['pred_'+k, 'res_'+k]
    pred = {'mean': np.broadcast_to(w @ y[tr], y.shape)}
    for name, keys in names.items():
        v = keys+(['command'] if risk and name != 'command' else [])
        pred[name] = ridge(np.mean([kernels[k] for k in v], axis=0), y, tr, w)
    losses = {}
    for k, p in pred.items():
        check(np.isfinite(p).all(), 'invalid task score')
        z = np.clip(p, 0, 1) if risk else p
        losses[k] = ((z-y)**2).mean(1)[dev]
    comparisons = [('H', 'split_CP'), ('H', 'res_CP'), ('raw_HCP', 'split_CP'),
                   ('split_wrongP', 'split_CP'), ('split_wrongH', 'split_CP'),
                   ('split_C', 'split_CP'), ('res_wrongP', 'res_CP')]
    info = dict(calls=[int(tr.sum()), int(dev.sum())], groups=[len(set(group[m])) for m in (tr, dev)],
                mse={k: float(unit_means(v, group[dev]).mean()) for k, v in losses.items()},
                gains={a+'_vs_'+b: contrast(losses, group[dev], a, b) for a, b in comparisons})
    if risk:
        a, b = directions(rec, dev)
        info['f1'] = {k: np.sign(p[a, 0]-p[b, 0]).astype(int).tolist() for k, p in pred.items()}
        info['counts'] = {label: sum(rec[i]['label'] == label for i in np.flatnonzero(dev))
                          for label in ('BLOCK', 'CONTACT', 'FREE')}
    with (out/(task+'.npz')).open('xb') as f:
        np.savez(f, groups=group, train=tr, indices=ids, target=y, **pred)
    return info


def main(out, f, tar):
    rows, unique, index, raw = load(f, tar)
    pred, report = relation(out, unique, raw)
    summary = dict(relation=report)
    for task in ('early', 'now', 'forward', 'risk'):
        summary[task] = downstream(out, task, rows, index, raw, pred)
        print(task, summary[task]['calls'], summary[task]['groups'], flush=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
