"""K1. One paired event per layout, two prespecified comparisons."""
from math import comb
from statistics import median

HYP = {'K_CLEAR':'CLEAR','K_INDEX':'NEAR_INDEX'}


def interval(k, n):
    def invert(x,q):
        lo,hi = 0.,1.
        for _ in range(60):
            mid = (lo+hi)/2
            cdf = sum(comb(n,i)*mid**i*(1-mid)**(n-i) for i in range(x+1))
            if cdf>q:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2
    return [invert(k-1,.9875) if k else 0.,invert(k,.0125) if k<n else 1.]


def compare(a,b):
    assert a.keys()==b.keys()
    gain, harm, cost, planned, saved, improved = 0,0,0,0,0,0
    for key,r in a.items():
        other=b[key]
        assert r['reference']==other['reference'] and r['offered']==other['offered']
        if r['decision']=='PASS' and other['decision']!='PASS':
            if r['truth']=='PENETRATION':
                harm+=1
            else:
                improved+=1
        elif r['decision']!='PASS' and other['decision']=='PASS':
            if r['truth']=='PENETRATION':
                saved+=1
                gain+=int(not r['offered'] and r['reference']<-.005)
            else:
                cost+=1
                planned+=int(r['offered'])
    return dict(rescue=gain,new_leak=harm,new_stop=cost,offered_stop=planned,
                avoided=saved,released=improved,hit=int(gain>0 and not harm and cost<=2 and not planned))


def layout(seed,rows):
    maps={}
    for r in rows:
        maps.setdefault((r['policy'],r['t']),{})[r['episode'],r['hint'],r['angle']]=r
    assert len(maps)==8 and all(len(x)==156 for x in maps.values())
    out={'seed':seed}
    for p in ['A16','A12','CLEAR','NEAR_INDEX']:
        for t in [15,24]:
            for baseline in ['A16','A12']:
                if baseline==p:
                    continue
                for name,value in compare(maps[p,t],maps[baseline,t]).items():
                    out[f'{p}_{baseline}_{t}_{name}']=value
        for name,value in compare(maps[p,24],maps[p,15]).items():
            out[f'{p}_rescan_{name}']=value
    return out


def aggregate(rows, clusters, formal, measures):
    totals={k:sum(c[k] for c in clusters) for k in clusters[0] if k!='seed'}
    result=dict(hypotheses={},paired=totals,groups={})
    for h,p in HYP.items():
        k=totals[p+'_A16_15_hit']
        lo,hi=interval(k,len(clusters))
        outcome='SUPPORTED' if lo>.10 else 'REFUTED' if hi<.10 else 'INCONCLUSIVE'
        result['hypotheses'][h]=dict(hits=k,n=len(clusters),ci975=[lo,hi],
            outcome=outcome if formal else 'DEVELOPMENT',new_leaks=totals[p+'_A16_15_new_leak'])
    groups={}
    for r in rows:
        key=f"{r['policy']}-{r['t']}-{r['offered']}"
        groups.setdefault(key,[]).append(r)
    for k,group in groups.items():
        result['groups'][k]=dict(**measures(group),triggers=sum(r['trigger'] for r in group),
            peak=max(r['peak'] for r in group),update_episode_ns=median(r['update_ns'] for r in group))
    return result
