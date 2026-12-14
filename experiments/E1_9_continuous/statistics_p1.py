import math
from collections import Counter

import numpy as np

from probe import POLICIES, LENGTHS


def interval(k, n):
    def lower(a):
        if a == 0:
            return 0.
        lo, hi = 0., 1.
        for _ in range(65):
            p = (lo+hi)/2
            tail = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(a,n+1))
            if tail > .0125:
                hi = p
            else:
                lo = p
        return lo
    return [lower(k), 1-lower(n-k)]


def passed(x):
    return x['decision']=='PASS'


def danger(x):
    return x['reference']=='PENETRATION'


def rates(data):
    bad = sum(map(danger,data))
    n = len(data)
    yes = sum(map(passed,data))
    leak = sum(passed(x) and danger(x) for x in data)
    unknown = sum(x['decision']=='UNKNOWN' for x in data)
    safe = yes-leak
    def rate(a,b):
        return [a,b,a/b if b else None]
    return dict(leak=rate(leak,bad), FSR=rate(leak,yes), safe_stop=rate(n-bad-safe,n-bad),
                coverage=rate(yes,n), unknown=rate(unknown,n), safe_yield=rate(safe,n),
                confusion=dict(Counter(x['reference']+'_'+x['decision'] for x in data)),
                observed=dict(Counter(x['reference']+'_'+x['observed'] for x in data)))


def summarize(rows, actions, seeds):
    key = {(x['seed'],x['blocked'],x['policy'],x['length']):x for x in rows}
    assert len(key)==len(rows)==40*len(seeds)
    assert len(actions)==len(seeds)*2==len({(x['seed'],x['blocked']) for x in actions})
    assert all(math.isfinite(x['min_m']) and (x['gap'] is None or math.isfinite(x['gap']))
               and x['decision'] in ['PASS','UNKNOWN','REJECT'] for x in rows)
    layout = {a['seed']:a['target_d'] for a in actions}
    flags = []
    for i in seeds:
        def r(b,p):
            return key[i,b,p,1.05]
        assert all(key[i,b,p,l] for p in POLICIES for b in (0,1) for l in LENGTHS)
        h = r(1,'HISTORY')
        h1 = h['witnesses']>0 and h['decision']=='REJECT' and r(1,'CURRENT')['observed']!='PENETRATION'
        h2 = (h1 and r(0,'HISTORY')['decision']=='PASS' and
              all(r(b,p)['decision']=='UNKNOWN' for b in [0,1] for p in ['CURRENT','DROP'])
              and r(1,'SWAP')['decision']=='PASS' and r(0,'SWAP')['decision']=='REJECT'
              and not any(passed(x) and danger(x) for x in rows if x['seed']==i and x['policy']=='HISTORY'))
        flags.append(dict(seed=i,H1=int(h1),H2=int(h2),witnesses=h['witnesses']))
    hypotheses = {}
    for name,target in [('H1',.80),('H2',.70)]:
        k = sum(x[name] for x in flags)
        lo,hi = interval(k,len(flags))
        hypotheses[name] = dict(k=k,n=len(flags),ci975=[lo,hi],target=target,
                                outcome='SUPPORTED' if lo>target else 'REFUTED' if hi<target else 'INCONCLUSIVE')
    results, yields = {}, {}
    for p in POLICIES:
        sub = [x for x in rows if x['policy']==p]
        results[p] = dict(all=rates(sub), stable=rates([x for x in sub if x['stable']]),
            near=rates([x for x in sub if layout[x['seed']]<.79]),
            far=rates([x for x in sub if layout[x['seed']]>=.79]),
            query_us=np.percentile([x['query_ns']/1000 for x in sub],[50,95]).tolist(),
            max_payload=max(x['payload'] for x in sub))
        yields[p] = np.array([sum(passed(x) and not danger(x) for x in sub if x['seed']==i)/8 for i in seeds])
    draws = np.random.default_rng(19333).integers(len(seeds),size=(10000,len(seeds)))
    contrasts = {}
    for k in ['KEY','CURRENT']:
        delta = yields['HISTORY']-yields[k]
        contrasts[k] = [float(delta.mean()),*np.percentile(delta[draws].mean(axis=1),[2.5,97.5]).tolist()]
    return dict(hypotheses=hypotheses, policies=results, safe_yield_difference=contrasts,
                unstable_physical=sum(not x['stable'] for x in rows if x['policy']=='HISTORY')), flags
