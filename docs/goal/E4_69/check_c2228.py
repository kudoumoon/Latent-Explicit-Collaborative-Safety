"""Verify C22-C28 public artifacts, costs, identities and reported arithmetic."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
from math import isclose

ROOT = Path(__file__).parent/'results'/'c22_28'


def check(condition, why):
    if not condition:
        raise ValueError(why)


def load(name):
    return json.loads((ROOT/name).read_bytes())


def main():
    jobs = {x['job']: x for x in load('jobs.json')}
    check(len(jobs)==11 and [k for k,x in jobs.items() if x['exit']] == ['e469cond1'], 'exits')
    check(jobs['e469cond1']['sha256']['uniform.npz'] ==
          jobs['e469cond2']['sha256']['uniform.npz'], 'changed first fit')
    mapping = {"22":["bridge1","summary.json","cases.csv","schedule.json"],"23":["anchor1","summary.json","effects.json"],"24":["wider1","summary.json","cases.csv","schedule.json"],"25":["window1","summary.json"],"26":["cost1","summary.json","assigned.json"],"27":["ambiguity1","summary.json"],"28":["cond2","summary.json","uniform.json","transfer.json"]}
    for stage, (job,*files) in mapping.items():
        for f in files:
            path = ROOT/('c'+stage+'_'+f)
            check(hashlib.sha256(path.read_bytes()).hexdigest()==jobs['e469'+job]['sha256'][f], f)
    base = {}
    for stage in ('c22_', 'c24_'):
        plan = load(stage+'schedule.json')
        keys = [tuple(r['key']) for r in plan]
        check(len(set(keys))==len(keys)==189,'population')
        with (ROOT/(stage+'cases.csv')).open() as f:
            rows = list(csv.DictReader(f))
        summary = load(stage+'summary.json')
        check(len(rows)==6*189*10, 'paired cases')
        for branch,arms in summary.items():
            rest = None
            for arm,record in arms.items():
                selected = [r for r in rows if r['scene']==branch and r['mode']==arm]
                check([tuple(int(r[t]) for t in ('history','side','prefix')) for r in selected]==keys,
                      'order')
                count = Counter()
                for j,r in enumerate(selected):
                    bill = int(r['paid'])
                    cols = plan[j]['orders'][arm]
                    check(0<bill<=64 and len(cols)==len(set(cols)) and bill-len(cols) in (0,24,48),
                          'charges')
                    check(float(r['brake'])>=-.001 and float(r['q'])<=.75,'braking')
                    count[r['truth']+'_'+r['status']] += 1
                    item = (r['truth'], r['status'], r['contact'], r['q'])
                    if arm in ('c21','eight'):
                        check(base.setdefault((branch,j), item)==item, 'C21 difference')
                check(sum(int(r['paid']) for r in selected)==record['paid'],'bill total')
                check(sum(int(r['contact']) for r in selected)==record['confirmed'],'contact')
                c = record['counts']
                check(sum(c.values())==648 and not any(c[k] for k in
                      ('PENETRATION_PASS','CONTACT_REJECT','FREE_REJECT')), 'verdict')
                residual = {k:n-count[k] for k,n in c.items()}
                check(min(residual.values())>=0 and sum(residual.values())==459 and
                      (rest is None or rest==residual), 'unaffected cohort')
                rest = residual
    costs = {m:sum(s[m]['paid'] for s in summary.values()) for m in summary['fixed']}
    check((costs['c21'],costs['eight'],costs['joint'])==(38712,31416,35784),'totals')
    check(load('c23_effects.json')['primary']['anchored']['max_gap_change'] < 1.e-11,'pair gap')
    for key,v in load('c25_summary.json').items():
        check(v['possible']==v['block'] and v['n']==2*v['block'],key)
        for row in v['measures'].values():
            check(row['paid']==v['n']*17*360*64 and row['timely']<=row['any']<=v['block'],key)
    cost = load('c26_summary.json')
    assignments = load('c26_assigned.json')
    for scene,s in cost.items():
        for arm,values in assignments['large'].items():
            picked = ['eight' if take else 'four' for take in values]
            pool = {m:[r for r in rows if r['scene']==scene and r['mode']==m]
                    for m in ('eight','four')}
            selected = [pool[m][i] for i,m in enumerate(picked)]
            check(sum(int(r['paid']) for r in selected)==s[arm]['paid'],arm)
            check(Counter(r['truth']+'_'+r['status'] for r in selected)==
                  Counter(s[arm]['counts']),arm)
    limits = load('c27_summary.json')['limits']
    check([limits[s]['forced_errors'] for s in ['departure','first','final']]==[247,59,0],'lower bound')
    for mode,report in load('c28_summary.json').items():
        models = load('c28_'+mode+'.json')
        check(sum(189-x['n'] for x in models.values())==189,'splits')
        for fold in models.values():
            check(max(m['projected_gradient'] for m in fold['models'].values())<1.e-5,'gradient')
        for model in report['models'].values():
            check(isclose(report['floor']+model['residual'],model['brier']),'decomposition')
    print('Public C22-C28 records agree. Sensor streams, runtime and holdouts not rerun.')


if __name__ == '__main__':
    main()
