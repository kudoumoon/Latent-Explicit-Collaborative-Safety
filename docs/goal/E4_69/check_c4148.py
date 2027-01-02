"""Standard library verifier for published C41–48 development data."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

ROOT = Path(__file__).resolve().parent/'results'/'c41_48'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


def integrity():
    jobs = {x['job'][4:]: x for x in read('jobs')}
    check(len(jobs) == 10 and all(x['exit'] == 0 for x in jobs.values()), 'exits')
    for i, name in enumerate(('guard1', 'touch1', 'corridor1', 'dispatch1', 'actuator1',
                              'suffix1', 'permit1', 'admission1'), 41):
        files = list(ROOT.glob(f'c{i}_*'))
        check(files, name)
        for f in files:
            key = f.name.split('_', 1)[1]
            check(hashlib.sha256(f.read_bytes()).hexdigest() == jobs[name]['sha256'][key], f.name)


def review():
    old = read('c41_exposure')
    check(sum(v['calls'] for v in old['arms'].values()) == 50506
          and len(old['late']) == 3 and sum(x['cost'] >= x['brake'] for x in old['late']) == 2,
          'deadlines')
    trials = read('c41_guard')
    check(len(trials) == 50 and sum(r['after_q'] for r in trials) == 5, 'controller')
    contacts = read('c42_touch')
    check(len({tuple(x['key']) for x in contacts['cases']}) == len(contacts['cases']) == 59, 'keys')
    for x in contacts['cases']:
        check(abs(x['reverse_m']) < .001 and x['geometry']['brake_lower_m'] > 0
              and x['forks']['zero_latency']['gap_m'] < -.001, 'witness')
    signals, gates = read('c43_summary'), read('c44_summary')
    for i in range(4):
        for m in ('multi_geometry', 'multi_hy', 'multi_shifted', 'multi_hy_novote', 'spread'):
            r = signals[f'{i}/{m}/0.1/0.01']
            check([r[k] for k in ('n','block','warn','timely','false','robust2')] ==
                  [16,8,7,5,1,4], 'alarm')
        a, b = gates[f'{i}/hy'], gates[f'{i}/H']
        check(a['columns']-b['columns'] == 160 and b['calls']-a['calls'] == 62, 'split')
    check(sum(r['calls'] for r in gates.values()) == 13091 and not any(
        r['expired'] for r in gates.values()), 'residential timing')
    events = read('c45_events')
    check(len(events) == 110 and len({(x['case'], x['trial']) for x in events}) == 110, 'trials')
    for r in events:
        check((r['state']=='PASS') == (r['case'] in ('pass','renew_pass'))
              and any(x['commit'] >= x['due'] for x in r['trace']) == (r['case']=='actuator_pause'),
              'stop')
    data = read('c48_metadata')['summary']
    check(data['rows'] == sum(data['by_row'].values()) == 1700 and data['blocks'] ==
          sum(data['by_block'].values()) == 128 and data['release'] == {'未签发':1700}, 'scope')


def comparison(stage):
    summary = read(stage+'_summary')
    timing = read(stage+'_timing')
    cases = defaultdict(dict)
    with (ROOT/(stage+'_cases.csv')).open() as stream:
        for r in csv.DictReader(stream):
            key = (r['scene'], int(r['history']), int(r['side']), int(r['prefix']))
            check(key not in cases[r['mode']] and 0 < int(r['paid']) <= 64
                  and float(r['brake']) >= -.001, 'request')
            cases[r['mode']][key] = r
    base = cases['C24']
    for m, data in cases.items():
        check(len(data) == 189*len(summary) and data.keys() == base.keys(), 'cohort')
        counts = Counter()
        tags = 0
        for scene, arms in summary.items():
            s = arms[m]
            rows = [v for k, v in data.items() if k[0] == scene]
            check(len(rows) == 189 and sum(int(r['paid']) for r in rows) == s['paid']
                  and sum(int(r['contact']) for r in rows) == s['confirmed'], 'cost')
            residual = Counter(s['counts'])
            residual.subtract(r['truth']+'_'+r['status'] for r in rows)
            check(min(residual.values()) >= 0 and sum(residual.values()) == 459
                  and sum(n for k,n in residual.items() if k.endswith('_PASS')) == 325
                  and sum(n for k,n in residual.items() if k.endswith('_REJECT')) == 134, 'departure')
            counts.update(s['counts'])
            tags += s['confirmed']
        fields = ('status','contact','q')
        changed = [k for k,r in data.items() if any(r[f]!=base[k][f] for f in fields)]
        check(all(r['truth'] == base[k]['truth'] for k,r in data.items()), 'labels')
        if stage == 'c46':
            t = timing['draw'][m]['all']
            late = t['overdue']
            expect = [] if m == 'C24' else [('draw',95,1,1),('draw',99,1,1)]
        else:
            t = timing[m]
            late = t['expired']
            expect = [('reverse',72,0,2)] if m == 'all' else []
        check(sorted(changed) == expect and sum(int(x['paid']) for x in data.values()) ==
              t['paid'] and sum(counts.values()) == 648*len(summary), 'pairing')
        yield dict(stage=stage, policy=m, n=sum(counts.values()), **dict(sorted(counts.items())),
                   confirmed=tags, changed=len(changed), expired=late, columns=t['paid'],
                   calls=t['calls'], price8=t['paid']+8*t['calls'], all_columns=416*sum(counts.values())+t['paid'])


if __name__ == '__main__':
    integrity()
    review()
    rows = [*comparison('c46'), *comparison('c47')]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue()
    if '--print' in sys.argv:
        print(data, end='')
    else:
        check(data == (ROOT/'paper.csv').read_text(), 'paper')
        print('C41–48 public tables OK')
