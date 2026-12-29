"""Independently calculate C5 gates, charged budgets and write effects from public receipts."""
from collections import Counter
from verify import rows, read, grouped, need, check, DANGER, verify_file, REPO, CODE, action


def first():
    out = read('d68eval1.json')
    actions = grouped('d68eval1.actions.csv','model')
    truth = {}
    for (m,), values in actions.items():
        alarms = Counter()
        calls, corrections = Counter(), Counter()
        sse = 0.
        seen = set()
        for row in values:
            key = tuple(int(row[k]) for k in ('history','side','prefix'))
            need(key not in seen,m)
            seen.add(key)
            label,base = row['truth'],row['V3']
            need(truth.setdefault(key,(label,base))==(label,base),key)
            y = label==DANGER
            p = float(row['risk'])
            high, src, q = p>=.5, row['source']=='1', row['q']=='1'
            hit = int(row['count_if_measured'])>0
            need((not hit or y) and 0<=p<=1,key)
            alarms['first_hit']+=hit
            alarms['miss']+=y and not high
            alarms['miss_permit']+=y and not high and base=='PASS'
            sse+=(p-y)**2
            triggers = dict(risk=high,source=src,q=q,union=high or src,old=high or q,
                            p_only=high and not src,source_only=src and not high)
            for rule,buy in triggers.items():
                active = base=='PASS' and buy
                calls[rule]+=active
                corrections[rule]+=active and hit
        need(len(seen)==1008,m)
        check(out[m],m,**alarms,brier=sse/1008)
        for rule, total in calls.items():
            n=corrections[rule]
            check(out[m]['gates'][rule],(m,rule),calls=total,fixed=n,unsafe_pass=28-n,
                  free_pass=568,contact_reject=0,unknown=0)
    need(Counter(truth.values())=={(DANGER,'PASS'):28,(DANGER,'REJECT'):368,
                                  ('FREE','PASS'):568,('CONTACT','PASS'):44},'baseline')
    for (m,j), vals in grouped('d68eval1.moments.csv','model','prefix').items():
        n=sum(int(r['n']) for r in vals)
        xx,yy,xy,se=(sum(float(r[k]) for r in vals) for k in ('sxx','syy','sxy','sse'))
        need(n==336*9,m)
        check(out[m]['gap'][j],(m,j),relative_skill=(2*xy-xx)/yy, mse=se/n,zero_sse=yy,
              centered_sse=xx+yy-2*xy)
    return truth


def second(truth):
    result=read('d68eval1.paid.json')
    caps=result['caps']
    entries={}
    misses=Counter()
    for x in rows('d68eval1.paid_first.csv'):
        key=tuple(int(x[k]) for k in ('history','side','prefix'))
        branch=int(x['branch'])
        need(truth[key]==(x['truth'],'PASS') and key[0]//28==int(x['family']),key)
        hit=int(x['count1'])>0
        need(not hit or x['truth']==DANGER,key)
        if not hit:
            misses[branch,key[0]//28]+=1
        if not hit and x['truth']==DANGER:
            entries[(branch,*key)]=int(x['tile1'])
    need(len(entries)==158,'unsafe branch count')
    check(result['costs'],'budgets',first_total=5760,first_fixed_total=94,
          unsafe_misses_total=158,second_total=[sum(min(c,v) for v in misses.values()) for c in caps])
    records=grouped('d68eval1.paid_misses.csv','model','address')
    for (model,site), vals in records.items():
        keys=[tuple(int(r[k]) for k in ('branch','history','side','prefix')) for r in vals]
        need(set(keys)==entries.keys() and len(keys)==len(entries),model)
        need(all(entries[k]!=int(r['tile2']) for k,r in zip(keys,vals)),site)
        for priority, score in result['fixed_second'][model][site].items():
            hits=[(int(r['branch']),int(r['family']),int(r['rank_'+priority]))
                  for r in vals if int(r['count2'])>0]
            counts=[[sum(f==j and rank<=n for _,f,rank in hits) for j in range(6)] for n in caps]
            check(score,(model,site,priority),full=len(hits),family=counts,
                  all=list(map(sum,counts)),center=[sum(b==4 and rank<=n for b,_,rank in hits) for n in caps])
    need(not result['legal_rejected_second'],'normal second rejection')


def writes():
    report=read('d68memory1.json')['policies']
    groups=grouped('d68memory1.memory_requests.csv','arm')
    for (m,), vals in groups.items():
        need(len(vals)==336 and {int(x['rank']) for x in vals}==set(range(1,337)),m)
        for cap,score in report[m].items():
            eligible=[x for x in vals if int(x['rank'])<=int(cap)]
            changed=[(x,j) for x in eligible for j in ('06','08')
                     if x['base_'+j]=='PASS' and x['after_'+j]=='REJECT']
            check(score,(m,cap),calls=len(eligible),fixed=sum(x['truth_'+j]==DANGER for x,j in changed),
                  removed_to_pass=sum(x['removed_'+j]=='PASS' for x,j in changed),
                  normal_lost=sum(x['truth_'+j]!=DANGER for x,j in changed))



def counterexamples():
    receipt = read('d68reverse1.receipt.json')
    verify_file(CODE.parent/'E4_67C22_segment/sensor.py', receipt['sensor'])
    verify_file(REPO/'docs/goal/E4_68D/d68live1.receipt.json', receipt['parent'])
    actual = {(r['scene'], action(r)): r for r in rows('d68live1.reviews.csv')
              if r['mode'] == 'all416'}
    truth = {(r['scene'], action(r)): float(r['gap']) for r in rows('d68live1.actions.csv')}
    report = read('d68reverse1.json')
    regimes = ('inward', 'fixed', 'outward')
    cohorts = grouped('d68reverse1.branches.csv', 'clock', 'before')
    need(set(cohorts)=={(c,k) for c in ('sample','decision','late') for k in regimes}, 'clocks')
    for (clock, before), cases in cohorts.items():
        need(len(cases)==len({action(r) for r in cases})==189, (clock,before))
        totals = {'old':Counter(), 'all':Counter()}
        for row in cases:
            key = before,action(row)
            anchor = actual[key]
            for field in ('nearest_event','old','truth','carry'):
                need(anchor[field]==row[field], (key,field))
            t, q = float(anchor['acquired']), float(anchor['decision'])
            times = {'sample':(t,q),'decision':(q,q),'late':(.625,.75)}
            need((float(row['t']),float(row['q']))==times[clock], (clock,key))
            gaps = [float(row[k]) for k in regimes]
            brakes = [float(row['brake_'+k]) for k in regimes]
            divergent = min(gaps) < -.001 <= max(gaps)
            need(divergent==bool(int(row['ambiguous'])) and min(brakes)==float(row['brake_min'])
                 and abs(truth[key]-float(row[before]))<1.e-10, key)
            if before=='outward' and row['old']=='1':
                g0=truth['fixed',action(row)]
                expected=g0+.1*(2*float(row['t'])-1)
                need(abs(expected-gaps[0])<1.e-10, ('axial reversal',key))
            for group, tally in totals.items():
                if group=='old' and row['old']=='0':
                    continue
                tally.update(n=1, ambiguous=int(divergent),
                             original_danger=int(truth[key]<-.001),
                             possible_danger=int(min(gaps)<-.001),
                             failed_brake=int(min(brakes)<-.001),
                             determined_ambiguous=int(divergent and row['carry']!='UNKNOWN'))
        for group,count in totals.items():
            check(report[clock][before][group], (clock,before,group), **count)


if __name__=='__main__':
    second(first())
    writes()
    counterexamples()
    print('OK. C5 gates, continuous supervision, budgets, writes and D5 counterfactuals.')
