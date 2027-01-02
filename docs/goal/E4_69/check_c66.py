"""Audit public C66 receipts, not a replay of private RGB-D measurements."""
from pathlib import Path
from statistics import median
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent / 'results'


def read(name):
    return json.loads((BASE/(name+'.json')).read_bytes())


def check(actual, expected):
    if actual != expected:
        raise ValueError((actual, expected))


def receipts(panel, rows):
    rank = {r['pair']: r['first'] for r in read('c65/rank')}
    origin = {x['i']: x for x in read('c65/home')
              if x['arm']=='fieldG' and x['width']==40}
    plan = read('c66/plans')
    prefix = read('c66/prefix')
    check((len(panel), len(rows), len(prefix)), (16, 240, 240))
    check(set(origin), set(map(int, panel)))
    for row, before in zip(rows, prefix):
        check({k: row[k] for k in before}, before)
        i, a, lead = row['i'], row['arm'], row['lead']
        old = origin[i]
        ref = panel[str(i)]
        check(old['truth'], ref['truth'])
        check(row['first'][32:], old['trace'][0]['extra'])
        check(len(set(row['first'])), 40)
        choice = rank[i//2]
        if a.startswith('own'):
            check(lead, i)
        elif a == 'reverse':
            check(lead, choice['H'] ^ 1)
        else:
            check(lead, choice[a[0] if len(a)==2 else 'H'])
        fixed = {'grid': [], 'uniform': list(range(39, 624, 78)), 'full': 'all'}
        expected = fixed[a] if a in fixed else plan[str(lead)]['H' if a=='reverse' else a[-1]]
        check(row['cols'], expected)
        cols = list(range(624)) if expected == 'all' else expected
        check(len(set(cols)), len(cols))
        check(row['extra'], 2*sum(360-30*(c%12==6) for c in cols))
        proof = row['proof']
        tick = old['tick']
        if proof:
            tick = proof['t']
            j = proof['j']
            check(tick in (0, 1) and tick+4 <= j <= 24, True)
            for p, d, t in zip(proof['pixel'], proof['distance'], (tick-1, tick), strict=True):
                v, u = divmod(p, 624)
                check(0 <= v < 360, True)
                allowed = (u in cols or u%12 == v%12 == 6) if t <= 0 else u in row['first']
                check(allowed and 0 <= d and d+.01+.1*(j-t)/24 < .199, True)
        check(row['tick'], tick)
        check(row['forward'], 40*(17 if tick is None else tick))
        check(row['timely'], tick is not None and tick+4 in ref['issue'])
    for a in sorted({r['arm'] for r in rows}):
        arm = {r['i']: r for r in rows if r['arm']==a}
        check(set(arm), set(origin))
        lead = [r for i, r in arm.items() if r['lead']==i]
        check(len(lead), 16 if a.startswith('own') else 8)
        for i, r in arm.items():
            if not a.startswith('own'):
                check((r['lead'], r['cols']), (arm[i^1]['lead'], arm[i^1]['cols']))
        charge = sum(r['extra'] for r in lead)
        print(a, 'first timely', sum(r['timely'] for r in lead),
              'all timely', [i for i, r in arm.items() if r['timely']],
              'false', [i for i, r in arm.items() if origin[i]['truth']=='FREE' and r['tick'] is not None],
              'changed tick', [(i, origin[i]['tick'], r['tick']) for i, r in arm.items()
                               if r['tick'] != origin[i]['tick']],
              'history pixels', charge, 'motion cols', sum(r['forward'] for r in arm.values()))
    print('baseline columns', sum(x['paid'] for x in origin.values()))


def motion(panel, rows):
    data = {r['i']: r for r in read('c66/motion')}
    check(set(data), set(map(int, panel)))
    for i, r in data.items():
        if i % 4 < 2:
            changed = [k for k, v in r['identity'].items() if data[i+2]['identity'][k]!=v]
            check(changed, ['archive'])
        for f in r['fields'].values():
            check([s['seed'] for s in f['seeds']], [6801, 6802, 6803])
            for x in f['seeds']:
                check(x['all'] == min(x['site'], x['rest']) and x['site'] <= x['fixed'], True)
                check(x['all'] < .199, x['hits'] > 0)
    for r in rows:
        if r['arm'] != 'grid' or not r['proof']:
            continue
        record = data[r['i']]
        witness = record['witness']
        y, x = divmod(r['proof']['pixel'][1], 624)
        check((witness['site'], witness['tick']), (y//12*52+x//12, r['proof']['j']))
        for tag, f in record['fields'].items():
            print('witness', r['i'], tag, f['risk'], witness['site'],
                  [(s['witness']['fixed'], s['witness']['rest'], s['hits']) for s in f['seeds']])

    dangerous = {i for i in data if panel[str(i)]['truth']=='BLOCK'}
    for mode in ('fixed', 'site', 'prior', 'all', 'risk'):
        for tag in ('static', 'G', 'H', 'X'):
            if mode == 'risk' and tag == 'static':
                continue
            values = {}
            for i, r in data.items():
                if mode == 'risk':
                    values[i] = -r['fields'][tag]['risk']
                elif r['static'][mode] is not None:
                    values[i] = r['static'][mode] if tag == 'static' else median(
                        z[mode] for z in r['fields'][tag]['seeds'])
            report = []
            for swap in (1, 2):
                pairs = [(i, i^swap) for i in dangerous if i in values and
                         i^swap in values and i^swap not in dangerous]
                report.append((sum(values[i]<values[j] for i, j in pairs),
                               sum(values[i]==values[j] for i, j in pairs), len(pairs)))
            hits = {i for i, v in values.items() if (v <= -.5 if mode == 'risk' else v < .199)}
            print(mode, tag, 'correct/tied/total', report, 'hit/false',
                  len(hits & dangerous), len(hits-dangerous))


if __name__ == '__main__':
    manifest = read('c66/jobs')
    for name, digest in manifest['sha256'].items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), digest)
    check([j['exit'] for j in manifest['runs']], [0, 0, 0])
    result = read('c66/decisions')
    receipts(**result)
    motion(**result)
    print('C66 receipts OK')
