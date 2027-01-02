"""Public receipt audit. Full optical replay needs the sealed C53 inputs."""
from pathlib import Path
from statistics import median
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
DIR = Path(__file__).resolve().parent / 'results'


def read(name):
    return json.loads((DIR / (name + '.json')).read_bytes())


def check(a, b):
    if a != b:
        raise ValueError((a, b))


def admission():
    rows = read('c65/admitted')
    check(len(rows), 16)
    for x in rows:
        check((x['valid'], x['active'], x['index_bytes']), (6240, 256, 780))
        check(x['H']['slots'], x['A']['slots'])
        check([v for v in x['H']['slots'] if v >= 4680], x['last']['slots'])
    for arm in ('H', 'A', 'last', 'G', 'R'):
        raw = live = restored = absent = 0
        for x in rows:
            y = x[arm]
            ordered = sorted(set(y['slots']))
            check(sorted(y['live'] + y['restored'] + y['absent']), ordered)
            check(y['live'], [k for k in ordered if k >= 6240-256])
            check(y['restored' if arm == 'A' else 'absent'], [])
            check(len(y['ns']), 5)
            raw += len(y['slots'])
            live += len(y['live'])
            restored += len(y['restored'])
            absent += len(y['absent'])
        print(arm, 'raw/live/restored/absent, warm ms', raw, live, restored, absent,
              median(median(x[arm]['ns']) for x in rows)/1e6)
    for name in ('load_ns', 'build_ns'):
        print(name, 'median ms', median(x[name] for x in rows)/1e6)
    return rows


def home():
    panel = {x['i']: x for x in read('c54/panel')}
    ranks = read('c65/rank')
    rows = read('c65/home')
    checks = admission()
    check(len(rows), 256)
    check(len(ranks), 8)
    idx = {(x['width'], x['arm'], x['i']): x for x in rows}
    check(len(idx), len(rows))
    check(sorted(x['i'] for x in checks), sorted(panel))
    for j, r in enumerate(ranks):
        i = 2*r['pair']
        for arm in ('H', 'G', 'R'):
            a, b = [u[arm] for u in r['risks']]
            check(r['first'][arm], i + int(b > a))
        lead, other = checks[2*j:2*j+2]
        check((lead['i'], other['i']), (r['first']['H'], r['first']['H'] ^ 1))
        check(lead['snapshot'], other['snapshot'])
    for x in rows:
        prior = panel[x['i']]
        check(x['truth'], prior['truth'])
        check(x['timely'], x['tick'] in prior['full_timely'])
        check(len(x['trace']), x['tick'] or 17)
        check(x['ref']['t'] if x['ref'] else None, x['tick'])
        if x['tick']:
            check(x['tick'] in prior['full_pairs'], True)
        total = 0
        for step in x['trace']:
            cols = step['extra']
            check(len(cols), len(set(cols)))
            check(all(0 <= c < 624 for c in cols), True)
            check(len(cols) >= 8 if x['arm'] == 'plus' else len(cols) == 8, True)
            check(step['covered'] <= step['visible'], True)
            if x['arm'] == 'plus':
                check(step['covered'], step['visible'])
            total += x['width'] - 8 + len(cols)
        check(total, x['paid'])
    for x in read('c64/home'):
        if x['feedback'] and x['arm'] in ('8G', '8H'):
            y = idx[x['width'], 'field'+x['arm'][1], x['i']]
            check(y['tick'], x['tick'])
            check([s['extra'] for s in y['trace']], [s[0] for s in x['trace']])
    for width in (40, 8):
        for arm in ('A', 'H', 'last', 'G', 'R', 'fieldG', 'fieldH', 'plus'):
            data = [idx[width, arm, i] for i in panel]
            print(width, arm, 'timely IDs, late/false, columns',
                  [x['i'] for x in data if x['timely']],
                  [(x['i'], x['truth'], x['tick']) for x in data if x['tick'] and not x['timely']],
                  sum(x['paid'] for x in data))
            if width == 40:
                for rule in ('H', 'G', 'R', 'original'):
                    first = [idx[width, arm, r['first'].get(rule, 2*r['pair'])] for r in ranks]
                    print(rule, 'first dangerous/timely/false/columns',
                          sum(x['truth'] == 'BLOCK' for x in first),
                          sum(x['timely'] for x in first),
                          sum(x['truth'] == 'FREE' and bool(x['tick']) for x in first),
                          sum(x['paid'] for x in first))
        changed = []
        for i in panel:
            a, b = [idx[width, k, i] for k in ('fieldH', 'plus')]
            check(a['tick'], b['tick'])
            # Additional samples can affect the next reprojection in this arm.
            check(a['trace'][0]['extra'], b['trace'][0]['extra'][:8])
            if any(l['extra'] != r['extra'][:8] for l, r in zip(a['trace'], b['trace'])):
                changed.append(i)
        print(width, 'different subsequent orders after feedback', changed)


def slates():
    for tag, book in read('c65/slate').items():
        data = book['orders']
        prior = read('c64/'+tag+'_schedule')
        physical = read('c61/'+tag)['rows']
        check(len(data), len(prior['single']))
        check(len(book['ranks']), len(prior['batch']))
        for x, old in zip(data, prior['single']):
            i, s, j = x['i'], x['s'], x['j']
            check((i, s, j), (old['i'], old['side'], old['j']))
            row = physical[2*i+s]
            check((x['n'], s, x['truth'], 'PASS'),
                  (row['i'], row['side'], row['truth'][j], row['base'][j]))
            c = old['cols']
            plans = {k: [c[k]] for k in ('H', 'RGB', 'center')}
            plans['both'] = list(dict.fromkeys([c['center'], c['H']]))
            check(x['plans'], plans)
            for arm, cols in plans.items():
                hit = [k for k in cols if row['scans'][k]['start'] is not None
                       and (.4, .6, .8)[j] > row['scans'][k]['start']]
                check(x['results'][arm], dict(hit=hit, state='REJECT' if hit else 'PASS'))
                if hit:
                    check(x['truth'], 'PENETRATION')
        for rule in ('H', 'E', 'longest', 'opposite_H', 'all'):
            group = data
            if rule != 'all':
                group = [data[r[rule]] for r in book['ranks']]
                for i, x in enumerate(group):
                    check((x['i'], x['s'], x['j']),
                          (i, *prior['batch'][i]['choices'][rule+'/center'][:2]))
            print(tag, rule, 'corrections/blocks',
                  {k: (sum(bool(x['results'][k]['hit']) for x in group),
                       sum(len(x['plans'][k]) for x in group)) for k in ('center', 'H', 'RGB', 'both')})


if __name__ == '__main__':
    jobs = read('c65/jobs')
    for name, digest in jobs['sha256'].items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), digest)
    check([x['exit'] for x in jobs['runs']], [0, 0, 0])
    home()
    slates()
    print('C65 receipts OK')
