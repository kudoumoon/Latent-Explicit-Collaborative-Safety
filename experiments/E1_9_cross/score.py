from collections import Counter
from math import comb
import numpy as np
from cross import POLICIES, SINGLES


def lower(k,n):
    if k==0:
        return 0.
    lo,hi=0.,1.
    for _ in range(60):
        p=(lo+hi)/2
        if sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))>.025:
            hi=p
        else:
            lo=p
    return lo


def correct(r):
    return r['decision']==('REJECT' if r['reference']=='PENETRATION' else 'PASS')


def score(rows,actions,seeds):
    idx={(r['seed'],r['bits'],r['policy'],r['axis']):r for r in rows}
    n=len(seeds)
    assert len(idx)==len(rows)==n*4*52*2
    assert len(actions)==4*n==len({(a['seed'],a['bits']) for a in actions})
    assert all(np.isfinite(r['min_m']) and (r['gap'] is None or np.isfinite(r['gap'])) for r in rows)
    reports=[]
    for i in seeds:
        entry=dict(seed=i)
        all_ok=True
        single_fails=False
        for bits in ('00','01','10','11'):
            def joint(k):
                return all(correct(idx[i,bits,k,j]) for j in (0,1))
            for policy in POLICIES:
                entry[bits+'_'+policy]=int(joint(policy))
            hits=[k for k in SINGLES if joint(k)]
            entry[bits+'_hits']=' '.join(hits)
            all_ok &= joint('ALL')
            single_fails |= not hits
        entry['C1']=int(all_ok and single_fails)
        reports.append(entry)
    k=sum(x['C1'] for x in reports)
    lo,hi=lower(k,n),1-lower(n-k,n)
    summary=dict(hypotheses=dict(C1=dict(k=k,n=n,ci95=[lo,hi],target=.80,
          outcome='SUPPORTED' if lo>.80 else 'REFUTED' if hi<.80 else 'INCONCLUSIVE')),policies={},
          clusters_with_joint_single={b:sum(bool(x[b+'_hits']) for x in reports)
                                       for b in ('00','01','10','11')})
    for name in list(POLICIES)+SINGLES:
        sub=[r for r in rows if r['policy']==name]
        bad=sum(x['reference']=='PENETRATION' for x in sub)
        yes=sum(x['decision']=='PASS' for x in sub)
        leak=sum(x['decision']=='PASS' and not correct(x) for x in sub)
        un=sum(x['decision']=='UNKNOWN' for x in sub)
        safe=len(sub)-bad
        def rate(a,b):
            return [a,b,a/b if b else None]
        summary['policies'][name]=dict(leak=rate(leak,bad),FSR=rate(leak,yes),
            safe_stop=rate(safe-yes+leak,safe),coverage=rate(yes,len(sub)),unknown=rate(un,len(sub)),
            safe_yield=rate(yes-leak,len(sub)),max_payload=max(r['payload'] for r in sub),
            query_us=np.percentile([r['ns']/1000 for r in sub],[50,95]).tolist(),
            confusion=dict(Counter(x['reference']+'_'+x['decision'] for x in sub)),
            axes={str(j):dict(Counter(x['reference']+'_'+x['decision'] for x in sub if x['axis']==j)) for j in (0,1)})
    return summary,reports
