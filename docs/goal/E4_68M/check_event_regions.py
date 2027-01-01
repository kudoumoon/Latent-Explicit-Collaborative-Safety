"""Recompute paired M84 interventions directly from published probabilities."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from check_reference import data, lineage, receipt, require


def macro(v,group):
    d = defaultdict(list)
    for value,key in zip(v,group,strict=True):
        d[key].append(value)
    m = [sum(a)/len(a) for a in d.values()]
    loo = [(sum(m)-x)/(len(m)-1) for x in m]
    return [len(m),sum(m)/len(m),min(loo),max(loo)]


def difference(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def recalc(arm,key):
    tab = arm[key]
    table = []
    for i,ps in enumerate(tab['p']):
        row = []
        for j,(high,low) in enumerate(ps):
            require(0.<=high<=1. and 0.<=low<=1.,'probability')
            out = []
            for u,sets in enumerate(tab['after'][i][j]):
                for v,(l,r) in enumerate(sets):
                    val = ((high-low)-(l-r))*.5
                    require(abs(val-tab['effect'][i][j][u][v])<1.e-12,'effect')
                    if not tab['unique'][i][j][v]:
                        require(abs(val)<1.e-12,'unread address')
                    out.append(val)
            row.append(out)
        table.append(row)
    return table


def coverage(tab):
    patterns = Counter()
    for i,actions in enumerate(tab['count']):
        pat = []
        for j,act in enumerate(actions):
            require(len(act)==2 and all(len(r)==24 for r in act),'clock count')
            for r in range(2):
                total = sum(act[r])
                unique = tab['unique'][i][j][r]
                require(0<=unique<=total<=96 and (unique>0)==(total>0),'support')
                pat.append(int(total>0))
            require(all(u+v<=4 for u,v in zip(*act)),'overlap')
        patterns[tuple(pat)] += 1
    return patterns


def analyze(p):
    lineage(p,parent='ticklaw1',core='scaledcore1',site='site1',inputs='expand1',taps='taps1')
    source = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/clock_regions.py'
    require(sha256(source.read_bytes()).hexdigest()==p['script'] and p['err']<1.e-10,'program')
    good = [i for i,j in enumerate(p['alt']) if j>=0]
    require(len(p['swaps'])==90 and len(good)==58,'comparisons')
    g = [p['component'][i] for i in good]
    print('unique',len(set(tuple(a[:2]) for a in p['swaps'])),
          len(set(tuple(p['swaps'][i][:2]) for i in good)),len(set(g)))
    margins = {}
    for name,arm in p['report'].items():
        print(name)
        for kind in ['pair','cross']:
            t = arm[kind]
            pattern = coverage(t)
            require(t['count']==p['report']['timed'][kind]['count'],'different sites')
            if name=='timed':
                print(kind,pattern)
        effects = recalc(arm,'pair')
        t = arm['pair']
        for part in [0,1,'rest','all']:
            changes = Counter()
            for i,ps in enumerate(t['p']):
                changed = t['after'][i][0][0][part] if type(part)==int else t[part][i][0]
                for j,(before,after) in enumerate(zip(ps[0],changed)):
                    changes[j,int(after>=.5)-int(before>=.5)] += 1
            print('danger gains/losses, legal gains/losses',part,
                  [changes[j,k] for j in (0,1) for k in (1,-1)])
        print('pair effects',[sum(a[0][j] for a in effects)/90 for j in range(8)])
        effects = recalc(arm,'cross')
        for idx in [0,2,4,6]:
            m = [a[idx]-max(abs(a[idx+1]),abs(b[idx]),abs(b[idx+1])) for a,b in effects]
            c = [a[idx]-a[idx+1]-b[idx]+b[idx+1] for a,b in effects]
            margins[name,idx] = m,c
            print(idx,macro(m,g),macro(c,g))
    m,c = margins['timed',4]
    for key in ['binary','shuffle']:
        print('M vs',key,macro(difference(m,margins[key,4][0]),g))
    print('C vs shifted',macro(difference(c,margins['timed',6][1]),g))


def support(p):
    good = [i for i,a in enumerate(p['alt']) if a>=0]
    require(len(set(tuple(row[:2]) for row in p['swaps']))==54,'unique rows')
    group = [p['component'][i] for i in good]
    arm = p['report']['timed']
    tab = arm['pair']
    both = [i for i,d in enumerate(tab['unique']) if all(d[0])]
    require(len(both)==41 and sum(row[0][0]>0 for row in tab['unique'])==83,'pair support')
    read = {tuple(p['swaps'][i][:2]) for i,d in enumerate(tab['unique']) if d[0][0]}
    require(len(read)==51,'deduplicated endpoints')
    full = arm['cross']
    subset = [i for i,c in enumerate(full['unique']) if all(n for row in c for n in row)]
    same_bin = [i for i,c in enumerate(full['count']) if any(
        all(v) for v in zip(*(row for pair in c for row in pair)))]
    require(len(subset)==16 and len(same_bin)==3,'joint support')
    effects = recalc(arm,'cross')
    margins = [a[4]-max(abs(a[5]),abs(b[4]),abs(b[5])) for a,b in effects]
    require(sum(m>0 for m in margins)==18 and sum(margins[i]>0 for i in subset)==3,'positive')
    base = tab['p']
    require(sum(d[0][0]>=.5 for d in base)==1 and sum(d[0][1]>=.5 for d in base)==0,'initial')
    for i,(a,b) in enumerate(row[0] for row in base):
        for left,right in [*tab['after'][i][0][0],tab['all'][i][0],tab['rest'][i][0]]:
            require((a>=.5)==(left>=.5) and (b>=.5)==(right>=.5),'frozen flip')
    print('full-support residual',macro([margins[i] for i in subset],[group[i] for i in subset]))


if __name__=='__main__':
    support(data('clockregion1'))
    analyze(data('clockregion1'))
    r,t = receipt('clockregion1'),receipt('test103')
    require(t['exit']==0 and t['commit']==r['commit'] and t['tests']==[761,3171],'tests')
