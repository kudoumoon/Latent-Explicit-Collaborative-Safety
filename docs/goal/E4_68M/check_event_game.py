"""Public M85 replay. Uses sealed peak products only, without sensor access."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path

from check_reference import data, receipt, require, lineage

ARMS = ('hy', 'geometry', 'shifted')


def shapley(values):
    terms = [0.]*4
    for order in permutations(range(4)):
        index = 0
        for member in order:
            new = index + (1 << member)
            terms[member] += (values[new]-values[index])/24
            index = new
    return terms


def validate(v):
    for key, field in [('alarm','phi'),('risk','psi')]:
        require(max(abs(a-b) for a,b in zip(shapley(v[key]),v[field],strict=True)) < 1.e-12,
                'contribution')
    for i,(r,a) in enumerate(zip(v['risk'],v['alarm'],strict=True)):
        require((r >= .5 or v['face'][i//8]) == a,'alarm')
    for r,a in zip(v['edit'],v['flags'],strict=True):
        require((r >= .5 or v['face'][1]) == a,'edit')
    require(0 <= v['random_drop'] <= 32*int(v['alarm'][-1]), 'random')
    require(not v['flags'][2] or v['alarm'][-1], 'monotone removal')


def metrics(v):
    y = v['alarm']
    edges = [y[i+1]-y[i] for i in range(0,16,2)]
    drop = int(y[15] and not v['flags'][0])
    return dict(drop=drop, random=v['random_drop']/32, delta=drop-v['random_drop']/32,
                alarm=y[15], prior=y[0], both=y[15] and not y[0],
                swap=y[15] and not y[14], solo=y[1] and not y[0],
                face=v['face'][1], fixed=v['fixed'][1]>=.5, nopoint=v['flags'][2],
                p_only=v['flags'][1], plus=max(edges)>0, minus=min(edges)<0,
                hit=v['count'][0][1]>0, phi=v['phi'][0]-v['random_phi'],
                psi=v['psi'][0]-v['random_psi'])


def macro(values, groups):
    means = [sum(v for v,g in zip(values,groups,strict=True) if g==k)/groups.count(k)
             for k in sorted(set(groups))]
    n = len(means)
    left = [(sum(means)-v)/(n-1) for v in means]
    return [n, *[round(v,7) for v in (sum(means)/n,min(left),max(left))]]


def analyze(p):
    for part,n in [('pair',90),('cross',58)]:
        rows = p['report'][part]
        ids = [r['index'] for r in rows]
        require(ids==[i for i in range(90) if part=='pair' or p['alt'][i]>=0] and len(ids)==n,
                'roster')
        groups = [p['component'][i] for i in ids]
        print(part,n,len(set(tuple(p['swaps'][i][:2]) for i in ids)),
              'P empty, N empty, unchanged draws',sum(not r['size'][0] for r in rows),
              sum(not r['size'][1] for r in rows),sum(r['unchanged'] for r in rows))
        table = {}
        for arm in ARMS:
            for row in rows:
                for v in row[arm]:
                    validate(v)
            base = [metrics(row[arm][0]) for row in rows]
            alt = [metrics(row[arm][1]) for row in rows] if part=='cross' else []
            print(arm,{k:round(sum(v[k] for v in base),5) for k in base[0]})
            print('alerts d/l',Counter((v['alarm'],v['prior']) for v in base),
                  'paired swap/solo',Counter((v['swap'],v['solo']) for v in base if v['both']))
            if alt:
                print('alt alarm,drop,random',*[sum(v[k] for v in alt)
                      for k in ('alarm','drop','random')])
            for key in ('delta','phi','psi'):
                diff = [v[key]-(alt[i][key] if alt else 0) for i,v in enumerate(base)]
                table[arm,key] = diff
                print(key,macro(diff,groups))
        for arm in ARMS[1:]:
            print('HY minus',arm,*[macro([a-b for a,b in zip(table['hy',k],table[arm,k])],
                                         groups) for k in ('delta','phi','psi')])

def strata(p):
    for arm in ARMS:
        for name, sel in [('all',lambda a:True),('requested',lambda a:a==0)]:
            tab, unique, wins = Counter(), set(), Counter()
            for row in p['report']['pair']:
                h,a,j,_ = p['swaps'][row['index']]
                if not sel(a):
                    continue
                unique.add((h,a))
                v = row[arm][0]
                d = metrics(v)
                tab[d['alarm'],d['nopoint'],d['drop'],d['p_only']] += 1
                if d['both']:
                    wins[d['swap'],d['solo'],d['plus'],d['minus']] += 1
            print(arm,name,len(unique),tab,wins)
        for action in (0,1):
            vs = [r[arm][action] for r in p['report']['cross']]
            print(arm,action,'P,N supports at first history',
                  [sum(v['count'][k][1]>0 for v in vs) for k in (0,1)])
    for i in (0,3,30,32,34,46):
        for arm in ('hy','geometry'):
            v = p['report']['pair'][i][arm][0]
            print(p['swaps'][i],arm,v['risk'][-1],v['edit'],v['risk'][14])

def verify():
    p = data('basisgame1')
    lineage(p,model='pipeline1',fit='transfer1',density='density1',core='scaledcore1',
            inputs='expand1',site='site1')
    r,t = receipt('basisgame1'),receipt('test104')
    code = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/source_game.py'
    require(sha256(code.read_bytes()).hexdigest()==p['script'] and
            r['hashes']['games.npz']==p['files']['games.npz'],'fingerprint')
    require(t['exit']==0 and r['commit']==t['commit'] and t['tests']==[766,3176],'tests')
    require(max(p['error'].values()) <= 1.e-6,'replay')
    require(sha256(Path(__file__).with_name('M85_protocol.md').read_bytes()).hexdigest() ==
            '48129229c7e8dab5bf41f12645c48bd484e8410d0d3bf3bb166b54e1f623073f','design')
    analyze(p)
    strata(p)


if __name__=='__main__':
    verify()
