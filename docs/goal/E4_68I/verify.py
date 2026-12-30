"""Verify released aggregates and provenance using Python 3.10+ standard library."""
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(key):
    return json.loads((RESULTS / (key+'.json')).read_bytes())


def flow(rows):
    for row in rows:
        p = row['total']
        for k, n in p.items():
            if isinstance(n, int) and k in row['parents'][0]:
                require(n == sum(x[k] for x in row['parents']), k)


def verify():
    runs = read('runs')
    require(len(runs) == 14 and [t for t, r in runs.items() if r['exit']] == ['i68trace1'],
            'include failed run')
    for name, r in runs.items():
        require(len(r['commit']) == 40 and r['start'] <= r['end']
                and r['branch'] == 'research/e4-v2', name)
        if 'done.json' in r['hashes']:
            require(sha256((RESULTS/(name+'.json')).read_bytes()).hexdigest()
                    == r['hashes']['done.json'], name)
    tr, angle = read('i68trace2'), read('i68angles1')
    require(sum(tr['visibility'].values()) == sum(angle['frames'].values()) == 49*143
            and tr['trace']['support_other'] == 0 and tr['trace']['all_tiles'] == 0
            and tr['trace']['fixed_negative'] == 143 and tr['unique_actions'] == 48
            and sum(g['n'] for g in tr['groups']) == 143, 'visibility')
    for k in ('role', 'axis', 'joint'):
        require(all(sum(g[n] for g in angle['totals'][k].values()) == total
                    for n, total in angle['totals']['total'].items()), k)
    motion = read('i68bind1')
    flow(motion['metrics'].values())
    require(motion['cohorts']['shared_misses'] == 143, 'common miss mask')
    for key, r in motion['metrics'].items():
        require(r['stable']['missed'] + r['varying']['missed'] == r['total']['missed']
                and r['total']['missed'] == 175+r['total']['new_miss']-r['total']['recovered'],
                key)
    owners = read('i68owner1')['totals']
    require(owners['BLOCK']['physical'] == {'BLOCK/FREE': 4, 'BLOCK/BLOCK': 3}
            and owners['FREE']['present']['swept_other'] == 0, 'withdrawals')
    a, b = read('i68review1'), read('i68last1')
    require(a['strata']['disputed'] == b['disputed'] and a['concentration']['net_one_sided'] == 22
            and a['methods']['geometry']['shadow'] == b['methods']['geometry']['shadow']
            and a['offline_any_address']['new_projection']['danger'] == 3, 'disagreement')
    for r in (a, b):
        require(all(m['tickets'] == 46 and m['extra_depth'] == 46*r['fee']
                    for m in r['methods'].values()), 'query cost')
    c = read('i68support1')['results']
    d = read('i68transfer1')['arms']
    for group in [c, d]:
        flow(group.values())
    require(c['protect_sphere']['total']['restored'] == 5 and
            d['measured_sphere']['total']['gained'] == 5, 'support')
    z = read('i68join1')['cohorts']
    require(z['residual']['n'] == z['overlap']['n']+z['outside_overlap']['n'] ==
            d['measured_sphere']['total']['missed'] == 159 and
            z['original_miss']['hit4'] == 2 and z['rescued']['original'] == 0, 'residual')
    e, m = read('i68decision1'), read('i68mixed1')
    require(e['inputs'] == m['inputs'], 'replay edition')
    for filename, value in e['inputs'].items():
        require(sha256((HERE.parent/'E4_68E'/filename).read_bytes()).hexdigest() == value,
                filename)
    for v in e['scores'].values():
        for row in v.values():
            require(row['columns'] == 567+31*row['paid'] and row['reject']+row['free_pass']
                    + row['pending'] == 567 and row['pending_contact'] == 60, 'queue')
    require(len(m['draws']) == 30, 'mixed draws')
    for v in m['draws'].values():
        require(v['upper'] == sum(min(10, sum(r)) for r in v['rooms'])
                and all(x+y+u == 435 and contact == 60 and x+y <= v['upper']
                        for x, y, u, contact in v['result'].values()), 'mixed ledger')
    print('E4.68-I receipts, overlaps, paired counts, costs and decision conservation OK')


if __name__ == '__main__':
    verify()
