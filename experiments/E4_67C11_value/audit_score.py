"""C11-A1 evaluator. Seal both observational passes before opening any references."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from wms.smb_evaluation import references
from .intake import dump, digest
from .replay import receipt


def verified(base, run, records, mode):
    index = receipt(run)
    meta = json.loads((run/'done.json').read_bytes())
    require(meta['mode'] == mode and len(index) == len(records) == 482
            and meta['parent'] == digest(base/'done.json'), 'prediction population')
    results = []
    for i, (r, entry) in enumerate(zip(records, index, strict=True)):
        path = run/entry['name']
        require(entry['name'] == f'{i:04d}.json' and digest(path) == entry['sha'],
                'record seal')
        x = json.loads(path.read_bytes())
        require(x['input_sha'] == entry['input_sha'] == r['sha'], 'pair by input')
        keys = ['v3', 'last'] if mode == 'geometry' else [mode]
        require(all(len(x[k]) == r['actions'] for k in keys), 'actions')
        results.append(x)
    return results


def arm(r):
    p = r['protocol']
    if p == 'main':
        return 'single' if r['actions'] == 1 else 'bank'
    if p == 'diverse' and r['family'] == 'F4':
        return 'diverse_ref'
    if p == 'f1_control':
        return 'f1_'+r['role']
    return p


def decision(x):
    return 'NA' if x['unsupported'] else x['decision']


def combined(v, points):
    if v == 'NA' or points['unsupported']:
        return 'NA', 'NA'
    now = 'REJECT' if points['current'] else v
    return now, 'REJECT' if points['history'] else now


def facts(r, g, p, labels):
    result = []
    for j, (a, b, m, ref) in enumerate(zip(g['last'], g['v3'], p['points'], labels, strict=True)):
        k = arm(r)
        if j == 1 and r['actions'] == 34:
            k += '_stop'
        if k == 'counterfactual' and not ref['static_safe']:
            k += '_static'
        last, v = decision(a), decision(b)
        now, all_old = combined(v, m)
        if m['unsupported']:
            evidence = 'NA'
        elif m['current']:
            evidence = 'current'
        elif m['history']:
            evidence = 'old_grid' if m['grid_history'] else (
                'old_non_grid' if m['grid_history'] == 0 else 'old_no_grid')
        else:
            evidence = 'no_strict_point'
        result.append(dict(protocol=k, trial=r['trial'], group=r['group'], scene=r['scene'],
                           idx=j, y=ref['status'], source=r['calibration']['mode'],
                           shape=str(r['dimensions']), last=last, v3=v, current=now,
                           any_old=all_old, evidence=evidence, reason=b['reason'],
                           missing=b['missing'], required=b['required'], physical=b['physical'],
                           point_na=m['unsupported'], states=[s for s, n in m['states'].items() if n],
                           current_grid=None if m['grid_current'] is None else bool(m['grid_current']), v3_source=b['source'],
                           point_first=m['first']))
    return result


def change(rows, a, b, target):
    sums = defaultdict(list)
    counts = Counter()
    for r in rows:
        x, y = r[a], r[b]
        counts[x+'>'+y] += 1
        if 'NA' not in (x, y):
            sums[r['scene']].append(int(y == target)-int(x == target))
    d = np.asarray([np.mean(v) for v in sums.values()])
    leave = (d.sum()-d)/(len(d)-1) if len(d) > 1 else None
    return dict(pairs=counts, scenes=len(d), target=target,
                improved=int((d > 0).sum()), worse=int((d < 0).sum()),
                mean=float(d.mean()) if len(d) else None,
                leave=None if leave is None else [float(leave.min()), float(leave.max())])


def split(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return d


def summarize(rows):
    methods = ('last', 'v3', 'current', 'any_old')
    goal = 'REJECT' if rows[0]['y'] == 'BLOCK' else 'PASS'
    details = {}
    for k, subset in split(rows, 'v3').items():
        details[k] = dict(reason=Counter(r['reason'] for r in subset),
                          evidence=Counter(r['evidence'] for r in subset),
                          has_state=Counter(s for r in subset for s in r['states']),
                          current_grid=sum(r['current_grid'] is True for r in subset),
                          grid_n=sum(r['current_grid'] is not None for r in subset),
                          gaps=sum(bool(r['missing']) for r in subset))
    return dict(n=len(rows), scenes=len({r['scene'] for r in rows}),
                groups=len({r['group'] for r in rows}), v3_breakdown=details,
                counts={k: Counter(r[k] for r in rows) for k in methods},
                changes={b: change(rows, a, b, goal) for a, b in zip(methods, methods[1:])})


def panel(rows):
    return {k: {y: summarize(yy) for y, yy in split(chunk, 'y').items()}
            for k, chunk in split(rows, 'protocol').items()}


def score(root, out, base, geo, points):
    records = receipt(base)
    g = verified(base, geo, records, 'geometry')
    p = verified(base, points, records, 'points')
    dev = Development(root, split='dev')
    refs = {}
    for protocol in ('main', 'diverse', 'counterfactual', 'f1_control'):
        refs.update(references(dev, protocol))
    require(len(refs) == len(records) == len(set(r['trial'] for r in records)) == 482, 'dev roster')
    rows, twins = [], defaultdict(list)
    for i, r in enumerate(records):
        labels = refs[r['trial']]
        if r.get('role') == 'uncertainty_only':
            twins[r['group']].append((r['full'], labels[0]['status'], g[i]['v3'], g[i]['last'],
                                      r['calibration'], p[i]['points']))
        rows.extend(facts(r, g[i], p[i], labels))
    pairs = Counter()
    for group in twins.values():
        x, y = group
        same = x[0] == y[0]
        require(not same or x[2:] == y[2:], 'same numeric prefix changed prediction')
        pairs['same='+str(same)+',opposite='+str({x[1], y[1]} == {'FREE', 'BLOCK'})] += 1
    require(len(rows) == len({(r['trial'],r['idx']) for r in rows}) == 8402, 'action count')
    stats = dict(protocol=panel(rows), f1_pairs=pairs,
                 by_axis={k: panel(q) for k, q in split(rows, 'source').items()},
                 by_depth={k: panel(q) for k, q in split(rows, 'shape').items()})
    costs = {}
    for name, raw in [('v3', g), ('last', g), ('points', p)]:
        costs[name] = dict(time_quantiles_s=np.quantile([r['times'][name] for r in raw],
                                                       [.5, .95, 1.]).tolist(),
                           shared_peak_worker_kib=max(r['times']['peak_worker_kib'] for r in raw))
    stats['costs'] = costs
    stats['payload'] = max(r['v3_log']['peak'] or 0 for r in g)
    dump(out/'done.json', dict(parents=[digest(q/'done.json') for q in (base, geo, points)],
                               index=dump(out/'private.json', rows),
                               summary=dump(out/'summary.json', stats)))


if __name__ == '__main__':
    score(*map(Path, sys.argv[1:]))
