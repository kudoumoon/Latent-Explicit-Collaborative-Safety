"""Independent CSV reconstruction of the same-snapshot feedback experiment."""
from collections import defaultdict
import csv
from itertools import permutations
import json
from math import isclose
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
SCENES = ('inward', 'fixed', 'outward')
COLUMNS = ('reject', 'danger_left', 'pass', 'legal_left')
CAPS = ('1', '4', '10', '20', '189')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def key(row):
    return (int(row['history']), int(row['side']), int(row['prefix']), row['scene'])


def read(filename):
    with (HERE/filename).open(newline='') as stream:
        yield from csv.DictReader(stream)


def main():
    summary = json.loads((HERE/'e68update1.json').read_bytes())
    q = {key(r):r for r in read('e68update1.requests.csv')}
    groups, by_action = defaultdict(list), defaultdict(list)
    live = {(key(r),r['mode']):r for r in read('e68live1.reviews.csv')
            if r['mode'] in ('near1','near32')}
    check(len(live)==1134 and len(q)==567, 'panel')
    for k, r in q.items():
        for mode, field in [('near1','first'),('near32','full')]:
            other = live[k,mode]
            check(r[field]==other['carry'] and r['truth']==other['truth'], k)
        first = live[k,'near1']
        check(float(r['left_carry'])==int(first['left_carry']) and
              isclose(float(r['removed_fraction']),float(first['shrink']),abs_tol=1e-12) and
              float(r['fresh_margin'])==float(first['fresh_margin']) and
              float(r[first['nearest_event']])==1., k)
        if r['first']=='UNKNOWN':
            groups[k[0]//36,k[3]].append(k)
            by_action[k[:3]].append(k)
        else:
            check(r['first']==r['full']=='REJECT', k)
            check(all(int(r[name])==0 for name in summary['queues']), k)
    active = [k for keys in groups.values() for k in keys]
    pairs = [(k,t) for keys in by_action.values() for k,t in permutations(keys,2)
             if q[k]['full']!='UNKNOWN' and q[t]['full']=='UNKNOWN']
    check(len(groups)==9 and len(active)==435 and len(pairs)==96, 'pending')
    check(sum(q[k]['full']=='PASS' for k in active)==74 and
          sum(q[k]['full']=='REJECT' for k in active)==13, 'available')
    probs = defaultdict(dict)
    for r in read('e68update1.response.csv'):
        bank = probs[r['model']]
        k = key(r)
        check(k not in bank, k)
        bank[k] = {tag:tuple(float(r[tag+'_'+c]) for c in COLUMNS) for tag in ('before','after')}
        check(all(min(v)>=0 and isclose(sum(v),1.,abs_tol=1e-12) for v in bank[k].values()), k)
    simple = {'few_left':('left_carry',-1),'removed':('removed_fraction',1),
              'clear_margin':('fresh_margin',1),'danger_margin':('fresh_margin',-1)}
    scores = {name:{k:sign*float(q[k][col]) for k in active} for name,(col,sign) in simple.items()}
    check(len(probs)==15 and probs.keys()==summary['paired'].keys(), 'model registry')
    for name, bank in probs.items():
        check(q.keys()==bank.keys(), name)
        for a in {k[:3] for k in q}:
            check(len({bank[a+(scene,)]['before'] for scene in SCENES})==1, 'prior leak')
        check(bank[96,1,0,'inward']==bank[96,1,0,'outward'], 'identical first reply')
        for tag, record in summary['paired'][name].items():
            p = {k:bank[k][tag] for k in active}
            gain = {k:v[0]+v[2] for k,v in p.items()}
            hazard = {k:v[0]+v[1] for k,v in p.items()}
            scores[name+'_'+tag] = gain
            scores[name+'_'+tag+'_risk'] = hazard
            check(record['pairs']==len(pairs) and
                  record['wins']==sum(gain[k]>gain[t] for k,t in pairs) and
                  record['ties']==sum(gain[k]==gain[t] for k,t in pairs), (name,tag))
            for metric, score, test in [
                    ('gain_mse',gain,lambda r:r['full']!='UNKNOWN'),
                    ('hazard_mse',hazard,lambda r:r['truth']=='PENETRATION'),
                    ('residual_mse',{k:v[1] for k,v in p.items()},
                     lambda r:r['truth']=='PENETRATION' and r['full']=='UNKNOWN')]:
                check(isclose(fmean((score[k]-test(q[k]))**2 for k in active),
                              record[metric],abs_tol=1e-12), (name,tag,metric))
    check(scores.keys()==summary['queues'].keys() and len(scores)==64, 'all strategies')
    for cap in CAPS:
        bound = summary['ceiling'][cap]
        n, limit, expected = 0, 0, 0.
        for candidates in groups.values():
            b = min(int(cap),len(candidates))
            settle = sum(q[k]['full']!='UNKNOWN' for k in candidates)
            n += b
            limit += min(b,settle)
            expected += b*settle/len(candidates)
        check(bound['calls']==n and bound['oracle']==limit and
              isclose(bound['random_mean'],expected), cap)
        for name, s in scores.items():
            paid = set()
            for candidates in groups.values():
                order = sorted(candidates,key=lambda k:(-s[k],k))
                check(all(int(q[k][name])==j for j,k in enumerate(order,1)), (name,cap))
                paid.update(order[:int(cap)])
            fixed = {k for k in paid if q[k]['full']!='UNKNOWN'}
            blocked = sum(q[k]['full']=='REJECT' for k in fixed)
            check(len(paid)==n and len(fixed)<=limit, cap)
            check(summary['queues'][name][cap]==dict(
                calls=n, columns=567+31*n, total=len(fixed), blocked=blocked,
                restored=len(fixed)-blocked, pending=435-len(fixed),
                danger_pending=145-blocked, contact_pending=60,
                family=[sum(k[0]//36==i for k in fixed) for i in range(3)],
                scenes=[sum(k[-1]==scene for k in fixed) for scene in SCENES]), (cap,name))
    print('PASS E4 feedback, 8,505 distributions before/after, 96 comparisons, 320 budgets')


if __name__=='__main__':
    main()
