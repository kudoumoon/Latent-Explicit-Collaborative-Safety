"""Compare sealed V11 forecasts on common targets and at fixed search budgets."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7E_query.predict import (
    ARMS, REF, C4, D, GEOM, USE, check, close, index, read, sha)
from experiments.E4_67C7D_support.score import aggregate
from experiments.E4_67C7E_query.labels import STATES

ALL = ARMS+REF
PROBS = ARMS+('zero', 'prior')
FOUR = tuple(m for m in ARMS if m != 'binary')+('prior',)


def choices(matrix, exclude=None):
    """One row per legal location, one column per method. First index wins ties."""
    check(len(matrix) > 0 and np.isfinite(matrix).all(), 'no address')
    v = matrix.copy()
    if exclude is not None:
        v[exclude] = -np.inf
    ids = v.argmax(0)
    ids[~np.isfinite(v.max(0))] = -1
    k = ALL.index('cg')
    if v[:, k].max() <= 0:
        ids[k] = -1
    return ids


def hits(y, ids):
    ok = ids >= 0
    z = np.zeros(len(ids), dtype=int)
    z[ok] = y[ids[ok]] == 0
    return z


def probe_stats(mask, values):
    state = values['state'][mask]
    n, f, b, bad = values['counts'][:, mask].astype(np.int64)
    counts = dict(cells=len(n), probes=int(n.sum()), empty=int((n == 0).sum()),
                  any_invalid=int((bad > 0).sum()), any_occluded=int((b > 0).sum()),
                  all_invalid=int(((bad == n) & (n > 0)).sum()),
                  incomplete=int(((n > 0) & (n > f+b+bad)).sum()),
                  occluded_outside_support=int(((b > 0) & (state != 0)).sum()),
                  invalid_probes=int(bad.sum()), occluded_probes=int(b.sum()))
    counts.update(dict(zip(STATES, np.bincount(state, minlength=4).tolist(), strict=True)))
    return counts


def scoring(i, g, p, y, labels, prior, metrics, dims, records, census):
    def add(key, j, v, methods=ALL):
        value = np.asarray(v, float)
        check(value.shape == (len(methods),) and np.isfinite(value).all(), 'statistics')
        check(dims.setdefault(key, methods) == methods, 'methods')
        metrics[key].append((g, i, int(j), value))

    mask = labels['mask']
    a, cell = np.nonzero(mask)
    check(np.array_equal(a, p['a']) and np.array_equal(cell, p['j']) and
          np.array_equal(labels['state'] == 0, y['count'] > 0), 'registration')
    census.update(probe_stats(mask, labels))
    s = labels['state'][mask]
    check(np.array_equal(np.bincount(a, minlength=34) > 0, USE), 'action scope')
    P = np.column_stack([p[m][:, 0] for m in ARMS]+[np.zeros(len(a)), np.full(len(a), prior[0])])
    raw = np.column_stack([P[:, :len(ARMS)]]+[p[m] for m in REF])
    multi = np.stack([p[m] for m in FOUR[:-1]]+[np.broadcast_to(prior, (len(a), 4))], axis=1)
    check((multi >= 0).all() and (P >= 0).all() and (P <= 1).all(), 'probability')
    close(multi.sum(2), 1.)
    se = (P-(s == 0)[:, None])**2
    se4 = ((multi-np.eye(4)[s, None, :])**2).sum(-1)
    chosen = choices(raw)
    add('one_per_history', -1, hits(s, chosen))
    if (s == 0).any():
        add('one_supported_history', -1, hits(s, chosen))
    for j in np.flatnonzero(USE):
        ids = np.flatnonzero(a == j)
        yj = s[ids]
        loc = cell[ids]
        label = str(y['labels'][j])
        pos = bool((yj == 0).any())
        check(pos == bool(y['count'][j].any()) and (not pos or label == 'BLOCK'), 'witness')
        first = choices(raw[ids])
        common = first[ALL.index('c4')]
        second = choices(raw[ids], common)
        top = hits(yj, first)
        again = hits(yj, second)
        fixed = ids[common]
        supported = bool(s[fixed] == 0)
        alarm = bool(p['c4_alarm'][j])
        add('fixed', j, se[fixed], PROBS)
        add('fixed_positive' if supported else 'fixed_negative', j, se[fixed], PROBS)
        add('fixed_prob_positive' if supported else 'fixed_prob_negative', j, P[fixed], PROBS)
        add('fixed_'+label, j, se[fixed], PROBS)
        add('all', j, se[ids].mean(0), PROBS)
        add('all_'+label, j, se[ids].mean(0), PROBS)
        add('four', j, se4[ids].mean(0), FOUR)
        add('four_fixed', j, se4[fixed], FOUR)
        for k, state in enumerate(STATES):
            subset = ids[yj == k]
            if len(subset):
                add('four_'+state, j, se4[subset].mean(0), FOUR)
                add('all_'+state, j, se[subset].mean(0), PROBS)
        if label == 'BLOCK':
            add('top', j, top)
            add('supported' if pos else 'missing', j, top)
            add('two', j, np.maximum(int(supported), again))
            if not alarm:
                add('miss', j, top)
                if not supported:
                    add('old_both_miss', j, top)
            if not supported and pos:
                add('second_chance', j, again)
            if j == 0:
                add('original', j, top)
        records.append(dict(i=i, g=g, j=int(j), label=label, witnessed=pos, alarm=alarm,
                            fixed_state=int(s[fixed]), fixed_p=P[fixed].tolist(),
                            top=top.tolist(), again=again.tolist(),
                            first=[int(loc[k]) if k >= 0 else -1 for k in first],
                            second=[int(loc[k]) if k >= 0 else -1 for k in second]))


def main(out, geom, pred, train, dev, pin, dt):
    ix = index(pred, pin)
    gi = index(geom, GEOM)
    tr = index(train, ix['train'])
    di = index(dev, dt)
    check(ix['geom'] == di['geom'] == tr['geom'] == GEOM and ix['c4'] == C4 and
          ix['previous'] == D and di['prediction'] == pin and di['split'] == 'dev'
          and tr['split'] == 'train' and sha(pred/'loss.json') == ix['trace']
          and sha(pred/'models.npz') == ix['models'], 'frozen')
    check(set(di['files']) == set(ix['files']) == {i for i in gi if gi[i]['split'] == 'dev'}
          and set(tr['files']) == {i for i in gi if gi[i]['split'] == 'train'}, 'split')
    train_counts, census = Counter(), Counter()
    for i, digest in tr['files'].items():
        labels = read(train, i+'.npz', digest)
        train_counts.update(probe_stats(labels['mask'], labels))
    check([train_counts[k] for k in STATES] == ix['counts'], 'training counts')
    metrics, dims, records = defaultdict(list), {}, []
    for i, digest in di['files'].items():
        scoring(i, gi[i]['group'], read(pred, i+'.npz', ix['files'][i]),
                read(geom, i+'.eval.npz', gi[i]['evaluation']), read(dev, i+'.npz', digest),
                ix['prior'], metrics, dims, records, census)
    expected = dict(fixed=759, fixed_positive=87, fixed_BLOCK=139, fixed_FREE=617,
                    fixed_CONTACT=3, original=8, top=139, supported=105, missing=34, miss=92,
                    second_chance=18, old_both_miss=45, one_per_history=23)
    check(all(len(metrics[k]) == n for k, n in expected.items()), 'scope')
    stats = {k: aggregate(rows, dims[k], False) for k, rows in metrics.items()}
    for m, n in zip(REF, (87, 87, 88, 88, 67), strict=True):
        check(stats['top'][m]['total'] == n, 'reference '+m)
    rows = {k: [[g, i, j, v.tolist()] for g, i, j, v in chunk] for k, chunk in metrics.items()}
    with (out/'private.json').open('x') as f:
        json.dump(dict(rows=rows, methods=dims, records=records), f, allow_nan=False)
    with (out/'summary.json').open('x') as f:
        json.dump(dict(stats=stats, prior=ix['prior'], train=train_counts, dev=census, pin=pin,
                       depth=dt, private=sha(out/'private.json')), f, allow_nan=False)
    print('verified', len(records), len(metrics))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
