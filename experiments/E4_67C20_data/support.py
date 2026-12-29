"""Crosswalk sealed C11 point evidence and V3 without inferring present validity."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.replay import receipt
from wms.safemove import require
from wms.smb import Development
from wms.smb_evaluation import references

PINS = ('4fd7ddcbdcca3fc2d83a6d087fe6cdc04799152cb04473f01a5108467639e5a6',
        '6933ba2363d6e6f801d81674241035c14abdc4d82123ddb1c3be45c8cc5ba336',
        '714635eea8bb793dd98260d483a569dc728c3e328fdc5e2551bd94aec60c5208')


class Scope:
    def __init__(self, data):
        self.root = data.root
        self.split = data.split
        self.rows = {p: [r for r in data.roster(p) if r['family'] != 'F4']
                     for p in ('f1_control', 'main', 'diverse', 'counterfactual')}

    def roster(self, protocol):
        return self.rows[protocol]


def witness(item, key):
    if item['unsupported']:
        return 'na'
    n, m = item[key], item['grid_'+key]
    require(n >= 0 and (m is None or 0 <= m <= n), 'nested support')
    if m is None:
        return 'no_grid'
    return 'grid' if m else 'native_only' if n else 'none'


def read_record(run, i, entry, record):
    path = run/entry['name']
    require(path.name == f'{i:04d}.json' and digest(path) == entry['sha'], 'prediction digest')
    data = json.loads(path.read_bytes())
    require(data['input_sha'] == entry['input_sha'] == record['sha'], 'input key')
    return data


def summarize(rows):
    z = Counter(n=len(rows), groups=len({r['group'] for r in rows}),
                scenes=len({r['scene'] for r in rows}), requests=len({r['trial'] for r in rows}))
    for r in rows:
        z[r['v3']] += 1
        z['current_'+r['current']] += 1
        z['old_'+r['old']] += 1
        if r['current'] == 'native_only':
            z['native_only_'+r['v3']] += 1
        if r['current'] == 'none' and r['old'] in ('grid', 'native_only'):
            z['only_old_'+r['v3']] += 1
        if r['current'] == r['old'] == 'none':
            z['neither_'+r['v3']] += 1
        for state in r['states']:
            z['any_'+state] += 1
    return z


def run(out, root, base, geo, pts):
    folders = [base, geo, pts]
    require(tuple(digest(p/'done.json') for p in folders) == PINS, 'C11 input seals')
    original, geometry, points = [receipt(p) for p in folders]
    require(len(original) == len(geometry) == len(points) == 482, 'C11 counts')
    for folder, mode in [(geo, 'geometry'), (pts, 'points')]:
        seal = json.loads((folder/'done.json').read_bytes())
        require(seal['mode'] == mode and seal['parent'] == PINS[0], 'C11 lineage')
    dev = Scope(Development(root, split='dev'))
    ref = {k: references(dev, k) for k in dev.rows}
    roster = {r['trial']: r for group in dev.rows.values() for r in group}
    rows, seen = [], set()
    for i, r in enumerate(original):
        if r['family'] == 'F4':
            continue
        t, group, scene = r['trial'], r['group'], r['scene']
        p, family = r['protocol'], r['family']
        require(t not in seen and all(r[k] == v for k, v in roster[t].items()), 'route')
        seen.add(t)
        g = read_record(geo, i, geometry[i], r)['v3']
        x = read_record(pts, i, points[i], r)['points']
        require(len(g) == r['actions'], 'actions')
        for j, (a, m, y) in enumerate(zip(g, x, ref[p][t], strict=True)):
            v = 'NA' if a['unsupported'] else a['decision']
            require(v in ('NA', 'PASS', 'REJECT', 'UNKNOWN'), 'V3 state')
            typ = 'original' if j == 0 else 'stop' if j == 1 else 'other'
            if p == 'counterfactual' and not y['static_safe']:
                typ = 'navigation'
            if p == 'f1_control':
                family = r['role']
            rows.append(dict(trial=t, group=group, scene=scene, family=family, protocol=p, idx=j,
                             kind=typ, y=y['status'], v3=v, current=witness(m, 'current'),
                             old=witness(m, 'history'), states=[s for s, n in m['states'].items() if n]))
    require(seen == set(roster) and len(rows) == 8402-18*34, 'full approved population')
    groups = defaultdict(list)
    for r in rows:
        p, f, y, k = r['protocol'], r['family'], r['y'], r['kind']
        for bucket in (k, 'moving') if k in ('original', 'other') else (k,):
            groups['/'.join([p, f, bucket, y])].append(r)
            groups['/'.join([p, 'all', bucket, y])].append(r)
    dump(out/'done.json', dict(inputs=PINS, details=dump(out/'private.json', rows),
                               summary=dump(out/'summary.json', {k: summarize(v)
                                                                for k, v in groups.items()})))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
