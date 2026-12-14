from collections import Counter
from math import comb
import numpy as np
from corner import POLICIES, ANGLES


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



def score(rows,actions,seeds):
    idx={(r['seed'],r['bits'],r['policy'],r['angle']):r for r in rows}
    n=len(seeds)
    assert len(idx)==len(rows)==n*2*8*21
    assert len(actions)==2*n==len({(a['seed'],a['bits']) for a in actions})
    assert all(np.isfinite(r['min_m']) and (r['gap'] is None or np.isfinite(r['gap'])) for r in rows)
    reports=[]
    for i in seeds:
        angles=[a for a in ANGLES if idx[i,'01','ALL',a]['F1']]
        reports.append(dict(seed=i,F1=int(bool(angles)),angles=' '.join(map(str,angles))))
    k=sum(r['F1'] for r in reports)
    lo,hi=lower(k,n),1-lower(n-k,n)
    summary=dict(hypotheses=dict(F1=dict(k=k,n=n,ci95=[lo,hi],target=.05,
          outcome='SUPPORTED' if lo>.05 else 'REFUTED' if hi<.05 else 'INCONCLUSIVE')),policies={})
    for name in POLICIES:
        sub=[r for r in rows if r['policy']==name]
        bad=sum(x['reference']=='PENETRATION' for x in sub)
        yes=sum(x['decision']=='PASS' for x in sub)
        leak=sum(x['decision']=='PASS' and x['reference']=='PENETRATION' for x in sub)
        un=sum(x['decision']=='UNKNOWN' for x in sub)
        safe=len(sub)-bad
        def rate(a,b):
            return [a,b,a/b if b else None]
        summary['policies'][name]=dict(leak=rate(leak,bad),FSR=rate(leak,yes),
            safe_stop=rate(safe-yes+leak,safe),coverage=rate(yes,len(sub)),unknown=rate(un,len(sub)),
            safe_yield=rate(yes-leak,len(sub)),max_payload=max(r['payload'] for r in sub),
            query_us=np.percentile([r['ns']/1000 for r in sub],[50,95]).tolist(),
            confusion=dict(Counter(x['reference']+'_'+x['decision'] for x in sub)),
            ambiguous=sum(not x['stable'] for x in sub))
    return summary,reports
