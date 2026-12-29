"""Measures for matched action readouts and C4's exact log-mean-exp decomposition."""
from collections import defaultdict
import numpy as np

from experiments.E4_67C2_local.run import check
from experiments.E4_67C4A_audit.run import MIRRORS


def matching(mask, support, cover):
    chosen = []
    available = mask & ~support
    for t in np.flatnonzero(mask & support):
        start = t//390*390
        pool = np.flatnonzero(available[start:start+390])+start
        if not len(pool):
            return None
        j = pool[np.argmin(np.abs(cover[pool]-cover[t]))]
        available[j] = False
        chosen.append(j)
    return np.asarray(chosen, dtype=int)


def impact(logit, scores, neutral, support, cover):
    live = np.isfinite(scores)
    check(live.any() and np.array_equal(live, np.isfinite(neutral)), 'masked domains')
    top = int(scores.argmax())
    norm = np.logaddexp.reduce(scores)
    weights = np.exp(scores-norm)
    measured = support & live
    result = dict(hit=int(support[top]), top_weight=float(weights[top]),
                  mass=float(weights[measured].sum()), uniform=float(measured.sum()/live.sum()),
                  effective=float(1/(weights @ weights)), blocks=int(live.sum()),
                  count=int(measured.sum()), alarm=int(logit >= 0))
    if np.shares_memory(neutral, scores):
        return result
    ctrl = matching(live, support, cover)
    changes = {'top': [top], 'all_support': np.flatnonzero(measured)}
    if ctrl is not None:
        changes['control'] = ctrl
        result['coverage_gap'] = float(np.abs(cover[ctrl]-cover[measured]).mean())
    for k, ix in changes.items():
        changed = scores.copy()
        changed[ix] = neutral[ix]
        drop = norm-np.logaddexp.reduce(changed)
        result[k] = float(drop)
        result[k+'_lost'] = int(logit >= 0 and logit-drop < 0)
        result[k+'_gained'] = int(logit < 0 and logit-drop >= 0)
    return result


def describe(rows):
    keys = sorted(set().union(*rows))
    stats = {}
    for k in keys:
        x = np.array([r[k] for r in rows if k in r])
        stats[k] = dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                        total=float(x.sum()), positive=int((x > 0).sum()))
    return stats


def prob(logits):
    return np.exp(-np.logaddexp(0., -logits))


def rank(a, b):
    return float(a > b)+.5*(a == b)


def evaluate(rows, method):
    pairs, all_rows, histories = defaultdict(list), defaultdict(list), defaultdict(list)
    alarms = defaultdict(list)
    for r in rows:
        g = r['group']
        a = np.array(r['logits'][method], dtype=float)
        for j, label in enumerate(r['labels']):
            if j == 1:
                continue
            all_rows[g].append(float((prob(a[j])-(label == 'BLOCK'))**2))
            alarms[label].append(int(a[j] >= 0))
        for i, j in MIRRORS:
            if {r['labels'][i], r['labels'][j]} != {'BLOCK', 'FREE'}:
                continue
            if r['labels'][j] == 'BLOCK':
                i, j = j, i
            pairs[g].append(rank(a[i], a[j]))
        if r['f1'] >= 0:
            histories[r['f1']].append((r['labels'][0], float(a[0])))
    gaps = []
    for k, v in sorted(histories.items()):
        check(len(v) == 2 and {l for l, x in v} == {'BLOCK', 'FREE'}, 'F1 pair')
        gap = dict(v)['BLOCK']-dict(v)['FREE']
        gaps.append(gap)
    check(len(gaps) == 4 and sum(map(len, pairs.values())) == 55 and
          [len(alarms[k]) for k in ('BLOCK', 'FREE', 'CONTACT')] == [139, 617, 3], 'scope')
    return dict(alarm={k: sum(v) for k, v in alarms.items()},
                f1=dict(gaps=gaps, wins=sum(rank(x, 0.) for x in gaps))), all_rows, pairs


def comparison(x, reference):
    check(x.keys() == reference.keys(), 'paired groups')
    vals = np.array([np.mean(x[g]) for g in sorted(x)])
    delta = vals-np.array([np.mean(reference[g]) for g in sorted(x)])
    leave = (delta.sum()-delta)/(len(delta)-1)
    raw = np.concatenate(list(x.values()))
    return dict(n=len(raw), groups=len(delta), macro=float(vals.mean()), micro=float(raw.mean()),
                total=float(raw.sum()), delta=float(delta.mean()), up=int((delta > 0).sum()),
                down=int((delta < 0).sum()), leave=[float(leave.min()), float(leave.max())])
