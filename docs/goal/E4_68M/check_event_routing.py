"""M76. Rebuild comparisons from public OOF scores and intervention endpoints."""
from hashlib import sha256
from math import exp, log1p
from pathlib import Path
from statistics import mean

import json
from check_reference import RESULTS, data, receipt, require, lineage
from check_event_field import close, summary
from check_event_witness import counts


def at(rows,h,a):
    row = rows[h*34+a]
    require(row[:2] == [h,a], 'lookup')
    return row


def loss(z,y):
    return [max(z,0.)+log1p(exp(-abs(z)))-y*z, (1./(1.+exp(-z))-y)**2]


def compare(rows, baseline, new):
    out = []
    for g in sorted(set(row[2] for row in rows)):
        per = []
        for row in rows:
            if row[2] == g:
                x,y = (loss(row[j],row[4]) for j in (baseline,new))
                per.append([x[0]-y[0],x[1]-y[1]])
        out.append(list(map(mean,zip(*per))))
    return [summary(list(part),list(range(len(out)))) for part in zip(*out)]


def score(p, key):
    j = 13+p['arms'].index(key)
    rows = p['roster']
    r = p['report'][key]
    prior = lambda x: x[13]>=0.
    yes = lambda x: x[j]>=0.
    hit = lambda x: bool(x[10] and x[11])
    require(counts(rows, yes)==r['alarm'], 'alarms')
    require(counts(rows, lambda x: yes(x) and not x[7])==r['extra'], 'extras')
    require(sum(hit(x) and yes(x) for x in rows)==r['joint'], 'hits')
    losses = list(map(mean,zip(*(loss(x[j],x[4]) for x in rows))))
    close(losses,[r['nll'],r['brier']])
    new = counts(rows, lambda x: yes(x) and not prior(x))
    lost = counts(rows, lambda x: not yes(x) and prior(x))
    req = counts(rows, lambda x: x[1]==0 and yes(x))
    print(key,'loss',*[round(x,6) for x in losses],r['alarm'],'joint',r['joint'],
          'new',new,'lost',lost,'request',req,'extra',r['extra'])
    before, after = [], r['after']
    for i,(h,k,a,p_size,n_size) in enumerate(p['pairs']):
        before.append([at(rows,h,a)[j],at(rows,k,a)[j]])
        for region, size in enumerate((p_size,n_size)):
            for result in after[i][region]:
                if not size:
                    close(result,before[i])
            if key in ('plain','geometry'):
                close(after[i][region][0],before[i])
                close(after[i][region][1],after[i][region][2])
    action = list(zip(before[90:148],before[148:]))
    print('rank/action/exact',sum(l>r for l,r in before[:90]),
          sum(x[0]>y[0] for x,y in action),
          sum(x[0]>=0.>max(x[1],*y) for x,y in action))
    paths = []
    for path in range(3):
        d = []
        for (x,y), post in zip(before,after):
            d.append([.5*(x-y-b[path][0]+b[path][1]) for b in post])
        paths.append(d)
    paths.append([[v-k-w for v,k,w in zip(y,a,b)] for y,a,b in zip(paths[2],paths[0],paths[1])])
    for path,tag in enumerate(('K','V','KV','interaction')):
        d = paths[path]
        part, units, groups = [], {}, []
        for i in range(90,148):
            h,k,a,u,v = p['pairs'][i]
            if not min(u,v):
                continue
            x,y = d[i]
            l,b = d[i+58]
            part.append(x-max(abs(y),abs(l),abs(b)))
            units.setdefault((h,a),[]).append(part[-1])
            groups.append(at(rows,h,a)[2])
        stat = summary(part,groups)
        require(len(part)==55 and len(units)==34,'support')
        if path==3:
            print('interaction mean abs P/N',*[round(mean(abs(t[region]) for t in d[90:148]),6)
                                                  for region in (0,1)])
            continue
        close(stat,r['strict'][path])
        flips = []
        for area in (0,1):
            edits = [(l,r,b[area][path][0],b[area][path][1])
                     for (l,r),b in zip(before[:90],after[:90])]
            flips.append([sum(l>=0.>x for l,r,x,y in edits),sum(l<0.<=x for l,r,x,y in edits),
                          sum(l>r and x<=y for l,r,x,y in edits),sum(l<=r and x>y for l,r,x,y in edits)])
        print(tag,'strict',stat[2],sum(mean(x)>1.e-10 for x in units.values()),
              round(stat[1],6),stat[4],*[round(x,5) for x in stat[-2:]],'P,N',flips)

def audit_interactions(p):
    for name in p['arms']:
        r = p['report'][name]
        j = 13+p['arms'].index(name)
        for area in (0,1):
            t = []
            for i,(h,k,a,m,n) in enumerate(p['pairs'][:90]):
                if not (m,n)[area]:
                    continue
                s = at(p['roster'],h,a)[j]
                key,val,both = [pair[0] for pair in r['after'][i][area]]
                t.append([s>=0.,key>=0.,val>=0.,both>=0.])
            print(name,'PN'[area],len(t),'start+, K only loss and kept by KV, V only loss and kept by KV, KV loss',
                  sum(s for s,k,v,b in t),sum(s and not k and b for s,k,v,b in t),
                  sum(s and not v and b for s,k,v,b in t),sum(s and not b for s,k,v,b in t))
    replay = json.loads((RESULTS/'M76_replay.json').read_bytes())
    require(len(replay)==16 and len({(row[0],row[4]) for row in replay})==16,'replay')
    for i,h,k,a,j,base,*scores in replay:
        require(p['pairs'][i][:3]==[h,k,a], 'raw case')
        close([at(p['roster'],h,a)[14]]+[l for l,r in p['report']['ratio']['after'][i][j]],
              [base]+scores)
    print('ratio vs pseudo alarm differences',
          sum((x[14]>=0.)!=(x[19]>=0.) for x in p['roster']))


def main():
    job = 'routing1'
    p = data(job)
    lineage(p, inputs='expand1',core='scaledcore1',cache='scaleobs1',taps='taps1',site='site1',split='wsplit1')
    reg = receipt('test90')
    require(reg['exit']==0 and reg['commit']==receipt(job)['commit'], 'regression')
    require(receipt(job)['hashes']['routing.npz']==p['files']['routing.npz'], 'artifact')
    module = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/event_routing.py'
    require(sha256(module.read_bytes()).hexdigest()==p['script'], 'script')
    require(len(p['fits'])==8 and all(len(fits)==4 and all(e<1.e-6 for _,e,_ in fits)
                                     for fits in p['fits'].values()),'fit convergence')
    prev = data('wscore1')
    rows = p['roster']
    require(len(rows)==len(prev['roster'])==1326 and p['arms'][0]=='plain','panel')
    for x,y in zip(rows,prev['roster']):
        require(x[:9]==y[:9] and x[12]==y[9] and abs(x[13]-x[12])<1.e-5 and
                (x[13]>=0.)==(x[12]>=0.), 'prior scores')
    for h,a,_,u,top,actual,t in prev['fields']['split']:
        require(at(rows,h,a)[9:12]==[top,int(u<.5),int(t==0)],'selector')
    ids = [i for i,a in enumerate(prev['alt']) if a>=0]
    expected = [[h,k,a] for h,a,k,_ in prev['pairs']]
    expected += [expected[i] for i in ids]+[expected[i][:2]+[prev['alt'][i]] for i in ids]
    require([row[:3] for row in p['pairs']]==expected,'intervention cases')
    require(all(p['pairs'][i][-2:]==p['pairs'][i+58][-2:] for i in range(90,148)), 'mask')
    for name in p['arms']:
        score(p,name)
    print('positive favours ratio. mean / improved groups / leave one out')
    for k in p['arms']:
        if k!='ratio':
            delta=compare(rows,13+p['arms'].index(k),13+p['arms'].index('ratio'))
            print(k,*[[round(a[i],7) for i in (1,4,6,7)] for a in delta])
    audit_interactions(p)
    print('M76 public checks passed')


if __name__ == '__main__':
    main()
