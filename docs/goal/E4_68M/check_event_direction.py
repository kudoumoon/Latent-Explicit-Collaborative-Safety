"""M79. Rebuild all candidate counts and matched contrasts from the public receipts."""
import json
from statistics import mean
from hashlib import sha256
from pathlib import Path
from math import exp
from check_reference import data, receipt, lineage, require
from check_event_field import close, summary


def count(r, pred):
    v = [0]*5
    for row in r:
        a,f,t = [row[k] for k in ('active','fixed','contact')]
        if pred(row):
            v[int(f) if a else 2 if f else 4 if t else 3] += 1
    return v


def contrast(u):
    x,y,z,w = u
    return (x-y)-(z-w)


def four(rows):
    return [sum(x>y for x,y,z,w in rows),sum(x>z for x,y,z,w in rows),
            sum(x>max(y,z) for x,y,z,w in rows), sum(x>=0>max(y,z,w) for x,y,z,w in rows),
            sum(contrast(v)>1.e-12 for v in rows)]


def main():
    p = data('singlelaw1')
    proof = receipt('singlelaw1')
    lineage(p,parent='pairchange2',joint='wjoint1',split='wsplit1')
    require(proof['hashes']['direction.npz']==p['files']['direction.npz'],'artifact')
    require(receipt('test95')['exit']==0 and receipt('test95')['commit']==proof['commit'],'regression')
    src = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/single_direction.py'
    require(sha256(src.read_bytes()).hexdigest()==p['script'],'source')
    require(len(p['fits'])==8 and sum(map(len,p['fits'].values()))==28,'fits')
    require(all(x[1]<1.e-6 for fits in p['fits'].values() for x in fits),'gradient')
    replay = json.loads((Path(__file__).parent/'results/M79_replay.json').read_bytes())
    require(replay['source']==proof['hashes']['done.json'],'replay')
    r = [dict(zip(p['columns'],row)) for row in p['roster']]
    require(len(r)==1326 and all((v['history'],v['action'])==divmod(i,34) for i,v in enumerate(r)),'rows')
    require(count(r,lambda v:True)==[54,42,249,977,4],'class totals')
    require(len(set((v['fold'],v['group']) for v in r))==11,'split')
    for tag in ['split','geometry']:
        print(tag,'state P N U outside', [sum(v[tag+'_state']==k for v in r) for k in range(4)],
              'abstain',sum(not v[tag+'_issued'] for v in r),
              'incomplete paths',sum(v[tag+'_available']<5 for v in r))
    def idx(h,a):
        return r[34*h+a]
    for name,row in p['report'].items():
        m = row['local']
        require(m['all'][0:3:2]==[137468,5160] and m['original'][0:3:2]==[4025,430],'coverage')
        for a in (m['by_state'],[x[1:] for x in m['parts']]):
            close([v/137468 for v in m['all']],[sum(x)/137468 for x in zip(*a)])
        rev = m['reverse']
        require(len(rev)==200 and len(set(v[1] for v in rev))==6,'opposite')
        require(replay[name][:2]==[m['all'][3],sum(v[2] for v in rev)],'raw match')
        if name=='independent':
            require(m['all'][3]==4839 and sum(v[2] for v in rev)==94,'M77 replay')
        print(name,'all',m['all'][3:5],round(m['all'][5]/5160,6),'orig',m['original'][3:5],
              'opposite correct/positive gap/content/swap',sum(v[2] for v in rev),
              *[sum(v[k]>1.e-12 for v in rev) for k in [3,4,5]],
              'NN PP',*[round(u[1]/u[0],6) for u in m['by_state'][::3]])
        for tag in ['split','geometry']:
            v = row[tag]
            field = name+'_'+tag
            def fired(x):
                return x[field]>=0.
            for key,sel in [('alarm',lambda x:True),('extra',lambda x:not x['baseline']),
                            ('pending',lambda x:not (x['baseline'] or x['reference'])),
                            ('original',lambda x:x['action']==0),
                            ('extra_original',lambda x:not x['baseline'] and x['action']==0)]:
                require(count(r,lambda x:sel(x) and fired(x))==v[key],key)
            require(sum(fired(x) and x[tag+'_issued'] and x[tag+'_state']==0 for x in r)==v['joint'],'joint')
            def err(x):
                return (1./(1.+exp(-x[field]))-x['active'])**2
            close([mean(err(x) for x in r)],[v['brier']])
            close([mean(err(x) for x in r if x['group']==g) for g,_ in v['parts']],[e for g,e in v['parts']])
            pairs = v['pairs']
            close(pairs['history'],[idx(h,a)[field]-idx(k,b)[field] for h,a,k,b in p['pairs']])
            own = [[idx(h,a)[field],idx(k,a)[field],idx(h,b)[field],idx(k,b)[field]]
                   for (h,a,k,_),b in zip(p['pairs'],p['alt']) if b>=0]
            require(len(own)==58 and own==pairs['own'],'reselection')
            print(tag,v['alarm'],v['extra'],v['original'],v['joint'],round(v['brier'],6),
                  'hist',sum(x>1.e-12 for x in pairs['history']),'four',four(own))
            if tag=='split':
                for anchor in ['first','other']:
                    u,w = pairs[anchor],pairs[anchor+'_exchange']
                    print(anchor,four(u),four(w),'positive content',
                          sum(contrast(x)>contrast(y)+1.e-12 for x,y in zip(u,w)))
    def measures(row):
        a = row['local']['parts']
        return [[x[6]/x[3] for x in a], [x[4]/x[3] for x in a],
                [x[1] for x in row['split']['parts']], [x[1] for x in row['geometry']['parts']]]
    base = measures(p['report']['direction'])
    for name,row in p['report'].items():
        diffs = [summary([x-y for x,y in zip(a,b)],range(11)) for a,b in zip(measures(row),base)]
        print(name,'other minus direction grouped mean, positive groups, leave-one-out',
              *[[round(v[i],7) for i in (1,4,6,7)] for v in diffs])
    print('M79 checks passed')


if __name__=='__main__':
    main()
