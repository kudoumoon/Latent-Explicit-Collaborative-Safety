"""Compare both outputs on exactly the same histories after sealing the readouts."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7C_relations.predict import (
    C4, USE, ARMS, FITS, check, close, index, read, sha)
from experiments.E4_67C7B_residual.score import (
    MIRRORS, PANEL, summary, prob, evidence, save)

BASE = '4418203956e0539502e8f65c26aab96b6f5034823b7d871840286842d30ee369'
LOCATION = ARMS+('cg',)


def totals(rows, names):
    g, _, _, v = zip(*rows)
    values = np.stack(v)
    check(values.shape == (len(rows), len(names)), 'measure size')
    return {name: dict(**summary(g, u), diff=summary(g, values[:, 0]-u))
            for name, u in zip(names, values.T, strict=True)}


def withdraw(full, base, delta, support, cover):
    gain = np.logaddexp.reduce(base+delta)-np.logaddexp.reduce(base)
    record = evidence(base, delta, full-gain, support, cover)
    close(full-record['drop'], record['without'])
    if 'ctrl' in record:
        close(full-record['ctrl_drop'], record['ctrl'])
    return record


def at_source(support, top):
    check((top >= -1).all() and (top < support.shape[1]).all(), 'address')
    valid = top >= 0
    hit = np.zeros_like(valid)
    m, j = np.nonzero(valid)
    hit[m, j] = support[j, top[m, j]]
    return hit


def per_history(i, g, p, y, metrics, cases):
    z = np.stack([p[m] for m in ARMS])
    top = np.stack([p[m+'_loc'].argmax(1) for m in ARMS]+[p['cg']])
    mask = p['cover'] > 0
    support, labels = y['count'] > 0, y['labels']
    check(np.isfinite(z[:, USE]).all() and np.isnan(z[:, 1]).all(), 'finite')
    check((top[:-1, USE] >= 0).all(), 'reader address')
    check(mask[np.arange(34), top][:len(ARMS), USE].all(), 'top projection')
    hit = at_source(support, top)
    alarm = z >= 0
    for m in ('shared', 'independent', 'tied'):
        s, d = p[m+'_base'], p[m+'_delta']
        check(np.array_equal(np.isfinite(s), mask), 'risk domain')
        norm = np.logaddexp.reduce(s[USE], 1)
        mu = (np.exp(s[USE]-norm[:, None])*d[USE]).sum(1)
        change = np.logaddexp.reduce(s[USE]+d[USE], 1)-norm
        if m == 'shared':
            close((change-mu), (p[m]-p['no_j'])[USE])
        if m == 'tied':
            close(s+d, p['tied_loc'])

    def add(key, j, v):
        metrics[key].append((g, i, int(j), np.asarray(v, float)))

    for j in np.flatnonzero(USE):
        name = str(labels[j])
        block = name == 'BLOCK'
        brier = (prob(z[:, j])-block)**2
        add('available', j, top[:, j] >= 0)
        add('brier', j, brier)
        add('brier_'+name, j, brier)
        add(name, j, alarm[:, j])
        if j == 0:
            add('original_'+name, j, alarm[:, j])
            add('original_brier', j, brier)
        row = dict(i=i, g=g, j=int(j), label=name, alarm=alarm[:, j].astype(int).tolist(),
                   loc=top[:, j].tolist(), logits=z[:, j].tolist())
        if block:
            row['supported'] = int(support[j].any())
            row['hit'] = hit[:, j].astype(int).tolist()
            add('top', j, hit[:, j])
            add('miss_hit', j, hit[:-1, j] & ~alarm[:, j])
            add('alarm_hit', j, hit[:-1, j] & alarm[:, j])
            if not alarm[ARMS.index('c4'), j]:
                add('fixed_miss', j, hit[:, j])
            if not alarm[ARMS.index('independent'), j]:
                add('private_miss', j, hit[:, j])
            if row['supported']:
                add('supported', j, hit[:, j])
                add('with_alarm', j, alarm[:, j])
                check((support[j] & mask[j]).any(), 'unreadable witness')
                for m in ('shared', 'independent', 'tied'):
                    row[m] = withdraw(p[m][j], p[m+'_base'][j], p[m+'_delta'][j],
                                      support[j], p['cover'][j])
            else:
                add('missing_alarm', j, alarm[:, j])
        cases.append(row)

    for a, b in MIRRORS:
        if {labels[a], labels[b]} == {'BLOCK', 'FREE'}:
            if labels[b] == 'BLOCK':
                a, b = b, a
            add('mirror_both', a, (top[:, a] >= 0) & (top[:, b] >= 0))
            gap = z[:, a]-z[:, b]
            add('rank', a, (gap > 0)+.5*(gap == 0))
            add('margin', a, gap)
        if labels[a] == labels[b] == 'BLOCK':
            x, v = support[a] & ~support[b], support[b] & ~support[a]
            right = (top[:, a] >= 0) & (top[:, b] >= 0)
            right[right] = x[top[right, a]] & v[top[right, b]]
            add('dual', a, right)
            if x.any() and v.any():
                add('exclusive', a, right)
                common = mask[a] & mask[b]
                if (x & common).any() and (v & common).any():
                    add('common', a, right)


def effects(cases, name):
    j = ARMS.index(name)
    rows = [r for r in cases if name in r]
    matched = [r for r in rows if 'ctrl' in r[name]]
    events = Counter()
    for r in rows:
        x = r[name]
        current = r['alarm'][j]
        changed = int(current and x['without'] < 0)
        events['original_alarm'] += current
        events['withdrawal_loss'] += changed
        events['withdrawal_gain'] += int(not current and x['without'] >= 0)
        events['lost_and_hit'] += changed*r['hit'][j]
        if 'ctrl' in x:
            events['matched_alarm'] += current
            events['matched_loss'] += changed
            events['control_loss'] += int(current and x['ctrl'] < 0)
            events['control_gain'] += int(not current and x['ctrl'] >= 0)
    return dict(n=len(rows), matched=len(matched), events=events,
                drop_minus_control=summary([r['g'] for r in matched],
                                           [r[name]['drop']-r[name]['ctrl_drop'] for r in matched]))


def paired(cases, other):
    """Keys encode comparator alarm, hit, then shared alarm, hit (BLOCK only)."""
    j = ARMS.index(other)
    out = defaultdict(Counter)
    for row in cases:
        a = row['alarm']
        if row['label'] == 'BLOCK':
            h = row['hit']
            code = f'{a[j]}{h[j]}{a[0]}{h[0]}'
            out['supported' if row['supported'] else 'missing'][code] += 1
        else:
            out[row['label']][f'{a[j]}{a[0]}'] += 1
    return out


def main(out, geom, pred, prev, pin):
    ix = index(pred, pin)
    gi = index(geom, PANEL)
    check(sha(prev/'summary.json') == BASE and (prev/'exit').read_text().strip() == '0', 'B')
    ref = json.loads((prev/'summary.json').read_bytes())['stats']
    check(ix['c4'] == C4 and set(ix['files']) == {i for i in gi if gi[i]['split'] == 'dev'}
          and sha(pred/'readers.npz') == ix['params'] and sha(pred/'loss.json') == ix['trace'],
          'fit manifest')
    cases, metrics = [], defaultdict(list)
    for i, digest in ix['files'].items():
        p = read(pred, i+'.npz', digest)
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        per_history(i, gi[i]['group'], p, y, metrics, cases)
    required = dict(brier=759, BLOCK=139, FREE=617, CONTACT=3, top=139, supported=105,
                    missing_alarm=34, dual=37, exclusive=23, common=10, rank=55, fixed_miss=92,
                    original_BLOCK=8, original_FREE=14, original_CONTACT=1, original_brier=23)
    check(all(len(metrics[k]) == n for k, n in required.items()), 'development panel')
    stats = {k: totals(v, LOCATION if len(v[0][-1]) == len(LOCATION) else ARMS)
             for k, v in metrics.items()}
    for k in set(stats) & set(ref):
        for key in ('total', 'macro'):
            close(stats[k]['c4'][key], ref[k]['full'][key])
    check(stats['fixed_miss']['c4']['total'] == 47 and stats['top']['cg']['total'] == 87
          and stats['exclusive']['cg']['total'] == 15
          and stats['mirror_both']['cg']['total'] == 42, 'reference')
    audit = {m: effects(cases, m) for m in ('shared', 'tied', 'independent')}
    tables = {m: paired(cases, m) for m in ARMS[1:]}
    rows = {k: [[g, i, j, v.tolist()] for g, i, j, v in values] for k, values in metrics.items()}
    save(out, 'private.json', dict(cases=cases, rows=rows, readers=LOCATION))
    save(out, 'summary.json', dict(pin=pin, c7b=BASE, sizes=ix['sizes'], stats=stats,
                                   evidence=audit, paired=tables))
    print('scored', len(cases), len(metrics), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
