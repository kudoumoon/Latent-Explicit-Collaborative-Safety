"""T3 public ledger check. Python standard library only, no private sensor data."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'results'


def check(ok, name):
    if not ok:
        raise ValueError(name)


def load(name):
    return json.loads((DATA / (name+'.json')).read_bytes())


def home():
    paid = load('c56/home_check')
    for stage in ('c54','c55'):
        panel = load(stage+'/panel')
        totals = load(stage+'/totals')
        check([r['i'] for r in panel]==load('c53/release'), 'overlap')
        check(len(totals)==16 and all(set(r['arms'])==set(totals) for r in panel), 'arms')
        for arm, value in totals.items():
            cost = calls = false_cost = 0
            timely, warned, false = [], [], []
            for r in panel:
                a = r['arms'][arm]
                check(32<=min(a['widths'])<=max(a['widths'])<=64 and
                      sum(a['widths'])==a['columns'] and
                      len(a['widths'])==a['calls']==(a['tick'] or 17), 'cost')
                cost += a['columns']
                calls += a['calls']
                check(a['timely']==(a['tick'] in r['full_timely']), 'timely')
                if a['tick']:
                    check(a['tick'] in r['full_pairs'], 'pair')
                    if r['truth']=='BLOCK':
                        warned.append(r['i'])
                        if a['timely']:
                            timely.append(r['i'])
                    else:
                        false.append(r['i'])
                        false_cost += a['columns']
            check(value==dict(columns=cost,calls=calls,false_cost=false_cost,
                              false=false,timely=timely,warned=warned), 'counts')
        check(sum(a['calls'] for a in totals.values())==paid[stage.upper()+'_paid'], 'bills')
        print(stage, 'attainable', [r['i'] for r in panel if r['truth']=='BLOCK' and r['full_timely']])


def posts():
    ledger = load('c56/posts_check')
    width = load('c56/sizes')['widths']
    summary = load('c56/summary')
    cases = {}
    with (DATA/'c56/charges.csv').open() as stream:
        for row in csv.DictReader(stream):
            m, i = row['mode'], int(row['row'])
            key = row['scene'], i, m
            check(key not in cases and int(row['probe'])==width[m][i] and
                  int(row['paid'])<=64 and int(row['past_brake'])==0, 'scope')
            cases[key] = row
    check(len(cases)==13608, 'receipts')
    for arm, report in ledger.items():
        rows = [r for (_,_,m),r in cases.items() if m==arm]
        for a,b in [('paid','columns'), ('calls','calls'), ('expired','expired')]:
            check(sum(int(r[a]) for r in rows)==report[b], b)
        counts = Counter()
        for scene, modes in summary.items():
            one = [r for r in rows if r['scene']==scene]
            check(len(one)==189 and sum(int(r['paid']) for r in one)==modes[arm]['paid']
                  and sum(int(r['contact']) for r in one)==modes[arm]['confirmed']
                  and modes[arm]['minimum_brake'] >= -.001, 'post decisions')
            counts.update(modes[arm]['counts'])
        check(sum(counts.values())==3888 and counts['PENETRATION_PASS']==0 and
              counts['PENETRATION_REJECT']==1407-report['expired'] and
              counts['FREE_PASS']==2362 and counts['CONTACT_PASS']==60 and
              counts['CONTACT_UNKNOWN']==59, 'system')
    factors = load('c57/factor')
    check(len({(r['scene'],r['row']) for r in factors})==len(factors)==1134, 'matched futures')
    costs = {}
    for arm in ('C24', 'E2','H2','opposite_H2','either2','all2'):
        for mode in ('single','paired'):
            cols = calls = 0
            for r in factors:
                raw = cases[r['scene'],r['row'],arm]
                x = r[mode] if width[arm][r['row']] else r['base']
                check(x[:3]==[raw['state'],int(raw['contact']),float(raw['q'])], 'paired status')
                if mode=='paired':
                    check(x[3:]==[int(raw['paid']),int(raw['calls'])], 'paired bill')
                cols += x[3]
                calls += x[4]
            costs[arm, mode] = cols, calls
            print(arm, mode, cols, calls, cols+8*calls)
    for arm in ('E2', 'H2', 'opposite_H2'):
        k = sum(bool(x) for x in width[arm])
        paired = sum(bool(width[arm][r['row']]) and r['single'] != r['paired'] for r in factors)
        n = sum(bool(x) for x in width['all2'])
        def price(a, m):
            cols, calls = costs[a, m]
            return cols+8*calls
        def benefit(a):
            return price(a, 'single')-price(a, 'paired')
        check(benefit(arm) == 16*paired, 'pair effect')
        print(arm, 'paired conversions', paired, 'interaction', benefit(arm)-benefit('all2'),
              'vs uniform pairing', round(benefit(arm)-k/n*benefit('all2'), 2))


if __name__ == '__main__':
    manifest = load('c57/jobs')
    jobs = manifest['runs']
    check(len(jobs) == 8 and [j['tag'] for j in jobs if j['exit']] == ['d_posts'], 'jobs')
    for path,pin in manifest['sha256'].items():
        if '/results/' in path:
            check(any(j['files'].get(Path(path).name) == pin for j in jobs), 'run binding')
        check(sha256((HERE.parents[2]/path).read_bytes()).hexdigest()==pin, path)
    home()
    posts()
