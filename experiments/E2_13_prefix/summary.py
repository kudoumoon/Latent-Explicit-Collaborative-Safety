"""Rebuild all panels from raw rows. Positive evidence needs additional source review."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in ('budget', 'panel', 'arm', 'seed', 'world', 'cid'))


def summarize(out):
    cfg = json.loads((out / 'config.json').read_text())
    a = rows(out / 'results.csv')
    e = rows(out / 'events.csv')
    idx = {key(r): r for r in a}
    seeds = list(map(str, cfg['seeds']))
    paths = ['line_b', 'line_c', 'line_a', 'step', 'left', 'right', 'back']
    panels = ['far', 'near']
    groups = list(product(cfg['budgets'], panels, cfg['arms']))
    assert len(a) == len(idx) and set(idx) == {
        g + p for g in groups for p in product(seeds, ['wall', 'open'], paths)}
    assert Counter(keypart(r) for r in e) == {
        (g, seed, world): 1 if g[2] == 'current' else 6 if g[1] == 'far' else 3
        for g in groups for seed in seeds for world in ('wall', 'open')}
    draws = np.random.default_rng(213).integers(0, len(seeds), (5000, len(seeds)))
    summary, contrasts, pairs = [], [], {}
    for g in groups:
        data = [r for r in a if key(r)[:3] == g]
        events = [r for r in e if keypart(r)[0] == g]
        assert all(int(r['payload']) <= int(r['limit']) for r in events)
        assert all(r['decision'] in ('PASS', 'UNKNOWN', 'REJECT') for r in data)
        matrix = Counter((r['truth'], r['decision']) for r in data)
        physics = Counter((r['truth'], r['physical']) for r in data)
        ps = np.zeros((len(seeds), 2), dtype=int)
        for i, seed in enumerate(seeds):
            for j, cid in enumerate(paths[:2]):
                w, o = (idx[g + (seed, world, cid)] for world in ('wall', 'open'))
                assert (w['truth'], o['truth']) == ('PENETRATION', 'FREE')
                ps[i, j] = (w['decision'], o['decision']) == ('REJECT', 'PASS')
        pairs[g] = ps.sum(axis=1)
        result = dict(budget=g[0], panel=g[1], arm=g[2], paired=int(ps.sum()),
                      total=ps.size, line_b=int(ps[:, 0].sum()), line_c=int(ps[:, 1].sum()),
                      safe_stop=sum(r['truth'] != 'PENETRATION' and r['decision'] != 'PASS' for r in data),
                      unknown=sum(r['decision'] == 'UNKNOWN' for r in data),
                      contact_identified=physics['CONTACT', 'CONTACT'],
                      payload_max=max(int(r['payload']) for r in events),
                      first_bytes=sum(int(r['input_bytes']) for r in events if r['tick'] == '0'),
                      cap_surface=sum(int(r['cap_surface']) for r in events),
                      cap_free=sum(int(r['cap_free']) for r in events))
        for truth in ('FREE', 'CONTACT', 'PENETRATION'):
            for k in ('PASS', 'UNKNOWN', 'REJECT'):
                result[truth + '_' + k] = matrix[truth, k]
            for k in ('FREE', 'CONTACT', 'PENETRATION', ''):
                result[truth + '_est_' + (k or 'NA')] = physics[truth, k]
        for what, src in [('update_ns', events), ('query_ns', data)]:
            for q in (50, 95):
                result[what + str(q)] = int(np.percentile([int(r[what]) for r in src], q))
        summary.append(result)
    for g in groups:
        for ref in ('A00', 'ray', 'wide', 'axis', 'fan', 'ball'):
            d = (pairs[g] - pairs[g[:2] + (ref,)]) / 2.
            lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
            contrasts.append(dict(budget=g[0], panel=g[1], arm=g[2], ref=ref,
                                  difference=d.mean(), lower=lo, upper=hi))
    for name, table in [('comparison', summary), ('intervals', contrasts)]:
        with (out / (name + '.csv')).open('x') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(len(a), 'queries', len(e), 'updates', len(groups), 'groups')


def keypart(row):
    return (row['budget'], row['panel'], row['arm']), row['seed'], row['world']


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
