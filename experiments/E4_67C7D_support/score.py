"""Score sealed development predictions. Only this task can read development labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7D_support.predict import (
    ARMS, C4, C7C, DIRECTION, MIRRORS, READERS, RISK, USE, check, close,
    contrasts, index, read, scores, sha)
from experiments.E4_67C7B_residual.score import PANEL, prob, save, summary

REF = '91a234b6a7ad2965a32b5c5a219024111ee031164a3b44507714824a9f7fd64e'
CONDITIONAL = ARMS+('train_fraction', 'prior_then_condition', 'condition_then_prior')


def rank(x):
    return (x > 0)+.5*(x == 0)


def auc(x, y):
    """All pairs X vs Y in the same history and mirror, ties half."""
    v = np.sort(y)
    check(len(x) > 0 and len(v) > 0, 'AUC denominator')
    return float(((np.searchsorted(v, x, 'left')+np.searchsorted(v, x, 'right'))/(2*len(v))).mean())


def balanced(delta, x, y):
    terms = []
    if x.any():
        terms.append(rank(delta[:, x]).mean(1))
    if y.any():
        terms.append(rank(-delta[:, y]).mean(1))
    check(bool(terms), 'empty pair')
    return np.mean(terms, axis=0)


def contrast_metrics(p, g, i, support, labels, pairs, add):
    bins = p['bins']
    cover = bins.sum(-1)
    for a, b, x, y, dq, diff in contrasts(bins, support):
        ids = x | y
        gap = np.zeros(len(ids))
        gap[ids] = np.log(cover[a, ids]/cover[b, ids])
        dense = []
        stripped = []
        for m in DIRECTION:
            if m == 'cover':
                raw = debiased = gap
            elif m == 'cg':
                raw = debiased = p['cg'][a]-p['cg'][b]
            else:
                debiased = np.einsum('jk,jk->j', dq, p[m+'_z'])
                check((debiased[~diff] == 0).all(), 'equal weights')
                raw = debiased+gap
            dense.append(raw)
            stripped.append(debiased)
        dual = x.any() and y.any()
        pairs.append(dict(i=i, g=g, a=a, nx=int(x.sum()), ny=int(y.sum()),
                          varies=int((ids & diff).sum()), both=bool(dual), labels=[labels[a], labels[b]]))
        for tag, d in [('net', np.stack(stripped)), ('raw', np.stack(dense))]:
            add('direction_'+tag, a, balanced(d, x, y), DIRECTION)
            if (ids & diff).any():
                add('varying_'+tag, a, balanced(d, x & diff, y & diff), DIRECTION)
            if dual:
                add('auc_'+tag, a, [auc(z[x], z[y]) for z in d], DIRECTION)
                add('dual_direction_'+tag, a, balanced(d, x, y), DIRECTION)


def per_history(p, y, g, i, prior, records, pairs, dimensions, metrics):
    def add(k, j, v, names=RISK):
        check(dimensions.setdefault(k, names) == names, 'method change')
        metrics[k].append((g, i, int(j), np.asarray(v, float)))

    bins = p['bins']
    cover = bins.sum(2)
    labels = y['labels']
    support = y['count'] > 0
    active = (support & (cover > 0)).any(1)
    check(np.array_equal(active[USE], support[USE].any(1)) and
          not active[USE & (labels != 'BLOCK')].any(), 'source labels')
    top, logits, conditional = [], [], []
    for m in READERS:
        if m in ARMS:
            vu = p[m]
            check(np.isnan(vu[1]).all() and np.isfinite(vu[USE]).all(), 'STOP and active')
            risk = np.full(len(USE), np.nan)
            witness = np.full(len(USE), np.nan)
            risk[USE] = np.logaddexp(vu[USE, 0], vu[USE, 1])
            witness[USE] = prob(vu[USE, 0]-vu[USE, 1])
            logits.append(risk)
            conditional.append(witness)
        elif m in RISK:
            logits.append(p[m])
        if m == 'cg':
            s = p[m]
            pos = np.where(s.max(1) > 0, s.argmax(1), -1)
        elif m == 'cover':
            pos = cover.argmax(1)
        elif m == 'independent':
            pos = p['independent_top']
        else:
            pos = scores(bins, p[m+'_z']).argmax(1)
        top.append(pos)
    z, pos = np.stack(logits), np.stack(top)
    check(np.isfinite(z[:, USE]).all() and np.isnan(z[:, 1]).all(), 'risk')
    check(((pos[:, USE] >= -1) & (pos[:, USE] < cover.shape[1])).all()
          and (pos[:-1, USE] >= 0).all()
          and (cover[np.arange(34), pos[:-1]][:, USE] > 0).all(), 'addresses')
    hit = np.zeros_like(pos, dtype=bool)
    m, j = np.nonzero(pos >= 0)
    hit[m, j] = support[j, pos[m, j]]
    alarm = z >= 0
    cond = np.vstack([*conditional, np.full(34, 111/163), np.full(34, prior[0]), np.full(34, prior[1])])
    check(np.isfinite(cond[:, USE]).all(), 'availability')
    old = RISK.index('c4')
    nr = len(RISK)
    for j in np.flatnonzero(USE):
        label = str(labels[j])
        block = label == 'BLOCK'
        err = (prob(z[:, j])-block)**2
        add('brier', j, err)
        add(label, j, alarm[:, j])
        add('brier_'+label, j, err)
        if j == 0:
            add('original_brier', j, err)
            add('original_'+label, j, alarm[:, j])
        add('available', j, pos[:, j] >= 0, READERS)
        item = dict(i=i, g=g, j=int(j), label=label, witness=bool(active[j]),
                    alarm=alarm[:, j].astype(int).tolist(), hit=hit[:, j].astype(int).tolist(),
                    cond=cond[:, j].tolist(), risk_logit=z[:, j].tolist(), top=pos[:, j].tolist())
        records.append(item)
        if not block:
            continue
        both = alarm[:, j] & hit[:nr, j]
        union = alarm[:, j] | hit[:nr, j]
        add('top', j, hit[:, j], READERS)
        add('both', j, both)
        add('union', j, union)
        add('miss_hit', j, hit[:nr, j] & ~alarm[:, j])
        if not alarm[old, j]:
            add('fixed_miss', j, hit[:, j], READERS)
        tag = 'supported' if active[j] else 'missing'
        add(tag+'_alarm', j, alarm[:, j])
        add(tag+'_pV_given_block', j, cond[:, j], CONDITIONAL)
        add('cond_brier', j, (cond[:, j]-active[j])**2, CONDITIONAL)
        if active[j]:
            add('supported_top', j, hit[:, j], READERS)
        if union[old]:
            add('old_loss', j, ~union)
        else:
            add('old_rescue', j, union)
            add('old_rescue_'+tag, j, union)
    for a, b in MIRRORS:
        if {labels[a], labels[b]} == {'BLOCK', 'FREE'}:
            if labels[b] == 'BLOCK':
                a, b = b, a
            add('rank', a, rank(z[:, a]-z[:, b]))
        if labels[a] == labels[b] == 'BLOCK':
            x, v = support[a] & ~support[b], support[b] & ~support[a]
            ok = (pos[:, a] >= 0) & (pos[:, b] >= 0)
            win = np.zeros_like(ok)
            win[ok] = x[pos[ok, a]] & v[pos[ok, b]]
            add('dual', a, win, READERS)
            if x.any() and v.any():
                add('exclusive', a, win, READERS)
                common = (cover[a] > 0) & (cover[b] > 0)
                if (x & common).any() and (v & common).any():
                    add('common', a, win, READERS)
    contrast_metrics(p, g, i, support, labels, pairs, add)


def aggregate(rows, methods, nested):
    groups = np.array([g for g, i, j, v in rows])
    vals = np.stack([v for g, i, j, v in rows])
    check(vals.shape == (len(rows), len(methods)), 'dimensions')
    keys = defaultdict(list)
    for g, i, j, v in rows:
        keys[g, i].append(v)
    h = np.asarray([g for g, i in keys])
    matrix = np.stack([np.mean(v, 0) for v in keys.values()])
    results = {}
    for k, m in enumerate(methods):
        report = summary(groups, vals[:, k])
        report['diff'] = summary(groups, vals[:, 0]-vals[:, k])
        if nested:
            report['history_first'] = summary(h, matrix[:, k])
            report['history_diff'] = summary(h, matrix[:, 0]-matrix[:, k])
        results[m] = report
    return results


def reference_prior(geom, gi):
    grouped = defaultdict(list)
    for i, r in gi.items():
        if r['split'] == 'train':
            y = read(geom, i+'.eval.npz', r['evaluation'])
            active = (y['count'][USE] > 0).any(1)
            eligible = y['labels'][USE] == 'BLOCK'
            grouped[r['group']].extend(active[eligible].tolist())
    check(sum(map(len, grouped.values())) == 163 and sum(map(sum, grouped.values())) == 111,
          'training reference')
    freq = [np.mean(v) for v in grouped.values() if v]
    return float(np.mean(freq)), len(freq)


def transitions(records, m):
    j = RISK.index(m)
    result = defaultdict(Counter)
    for row in records:
        a, h = row['alarm'], row['hit']
        if row['label'] == 'BLOCK':
            key = 'supported' if row['witness'] else 'missing'
            result[key][f'{a[j]}{h[j]}{a[0]}{h[0]}'] += 1
        else:
            result[row['label']][f'{a[j]}{a[0]}'] += 1
    return result


def inventory(units):
    sizes = Counter(r.get('group', r.get('g')) for r in units)
    return dict(n=len(units), group_sizes=sorted(sizes.values()),
                cells=sum(u['nx']+u['ny'] for u in units),
                varying=sum(u.get('varying', u.get('varies')) for u in units),
                both=sum(int(u['nx'] > 0 and u['ny'] > 0) for u in units))


def main(out, geom, pred, sc, pin):
    ix, gi = index(pred, pin), index(geom, PANEL)
    check(ix['c4'] == C4 and ix['c7c'] == C7C and
          set(ix['files']) == {i for i, v in gi.items() if v['split'] == 'dev'}, 'split')
    for name, key in [('pairs.json', 'pairs'), ('loss.json', 'trace'), ('models.npz', 'models')]:
        check(sha(pred/name) == ix[key], 'training files')
    check(sha(sc/'summary.json') == REF and (sc/'exit').read_text().strip() == '0', 'C7-C')
    ref = json.loads((sc/'summary.json').read_bytes())['stats']
    cond, train_groups = reference_prior(geom, gi)
    prior = [ix['group_prior'], cond]
    records, pairs, dimensions, metrics = [], [], {}, defaultdict(list)
    for i, digest in ix['files'].items():
        p = read(pred, i+'.npz', digest)
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        per_history(p, y, gi[i]['group'], i, prior, records, pairs, dimensions, metrics)
    required = dict(brier=759, BLOCK=139, FREE=617, CONTACT=3, rank=55, dual=37,
                    supported_top=105, missing_alarm=34, exclusive=23, common=10, auc_net=10,
                    old_loss=94, old_rescue=45, old_rescue_missing=32, old_rescue_supported=13,
                    fixed_miss=92, cond_brier=139, original_BLOCK=8, original_FREE=14, original_CONTACT=1)
    check(all(len(metrics[k]) == n for k, n in required.items()), 'development panel')
    stats = {k: aggregate(rows, dimensions[k], dimensions[k] == DIRECTION)
             for k, rows in metrics.items()}
    for k in set(stats) & set(ref):
        for m in ('c4', 'independent', 'cg'):
            if m in stats[k] and m in ref[k]:
                for key in ('total', 'macro'):
                    close(stats[k][m][key], ref[k][m][key])
    for m in RISK:
        close(stats['union'][m]['total'],
              94+stats['old_rescue'][m]['total']-stats['old_loss'][m]['total'])
    tables = {m: transitions(records, m) for m in RISK[1:]}
    rows = {k: [[g, i, j, v.tolist()] for g, i, j, v in values] for k, values in metrics.items()}
    train = inventory(json.loads((pred/'pairs.json').read_bytes()))
    save(out, 'private.json', dict(records=records, pairs=pairs, methods=dimensions, rows=rows))
    save(out, 'summary.json', dict(pin=pin, c7c=REF, train=train, counts=ix['counts'],
        priors=[111/163, *prior], positive_groups=train_groups, dev=inventory(pairs),
        stats=stats, transitions=tables))
    print('verified', len(records), len(metrics), inventory(pairs), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
