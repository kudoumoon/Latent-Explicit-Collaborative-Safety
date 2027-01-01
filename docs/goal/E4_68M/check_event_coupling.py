"""Verify fixed marginal invariants and paired development comparisons."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json

from check_reference import data, lineage, receipt, RESULTS, require
from check_event_field import close, summary


def compare(r,name,base):
    rows=r[name]['groups']
    diffs=[]
    for a,b in zip(rows,r[base]['groups']):
        require(a[:2]==b[:2], 'group identity')
        diffs.append((b[3]-a[3])/a[1])
    return summary(diffs,range(len(diffs)))


def main():
    job='fixlaw1'
    p=data(job)
    prev=data('pairchange2')['report']['independent']
    lineage(p,inputs='expand1',site='site1',core='scaledcore1',cache='scaleobs1',taps='taps1',parent='pairchange2')
    require(receipt('test93')['exit']==0 and receipt('test93')['commit']==receipt(job)['commit'],'tests')
    prog=Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/fixed_pair.py'
    require(sha256(prog.read_bytes()).hexdigest()==p['script'],'source')
    audit=json.loads((RESULTS/'M78_replay.json').read_bytes())
    require(p['files']==audit['files'] and receipt(job)['hashes']['coupling.npz']==p['files']['coupling.npz'],'hash')
    require(len(p['fits'])==8 and all(len(v)==4 and all(row[1]<1.e-6 for row in v)
                                      for v in p['fits'].values()),'fits')
    r=p['report']
    require(len(r)==9 and (p['known'],p['unknown'])==(137468,742),'coverage')
    close(prev['all'],r['independent']['all'])
    print('constant',audit['constant'])
    for name,row in r.items():
        a=row['all']
        err,bad,loss=audit['scores'][name]
        require(err<1.e-10 and bad==row['triangles'][1] and abs(loss-a[2]/a[0])<1.e-12,'audit')
        for key in ('groups','fixed','classes'):
            offset=int(key=='groups')
            full=[sum(x) for x in zip(*(v[offset:] for v in row[key]))]
            close([x/a[0] for x in full],[x/a[0] for x in a])
            for x,y in zip(prev[key],row[key]):
                u,v=x[offset:],y[offset:]
                require(u[0]==v[0] and u[4:7]==v[4:7], 'orientation')
                close([u[3],u[1]-v[1]],[v[3],u[2]-v[2]])
        for x,y,(added,removed) in zip(prev['classes'],row['classes'],row['changes']):
            require(y[7]-x[7]==added-removed, 'switch change')
        if name=='independent':
            for key in ('classes','groups','fixed'):
                for x,y in zip(prev[key],row[key]):
                    close(x,y)
        op=row['original']
        print(name,'micro,macro,orig',round(a[2]/a[0],8),
              round(mean(u[3]/u[1] for u in row['groups']),8),round(op[2]/op[0],8),
              'change,NN,PP',a[-1],row['classes'][0][-2],row['classes'][3][-2],
              'original',op[8],op[7]-op[8], 'triangles',row['triangles'],
              'changes',row['changes'])
    for key in r:
        stat=compare(r,'joint',key)
        print(key,'positive favours HY',*[round(stat[i],9) for i in (1,4,6,7)])
    examples=json.loads((RESULTS/'M78_examples.json').read_bytes())
    for key,v in examples.items():
        require(sum(v['bad_by_group'])==r[key]['triangles'][1],'conflicts')
        for x in v['examples']:
            d=[p[1]+p[2] for p in x['tables']]
            close(d,x['change'])
            close([max(2.*max(d)-sum(d),sum(d)-2.)],[x['violation']])
        if v['examples']:
            close([v['examples'][1]['violation']],[r[key]['triangles'][2]])
    print('M78 public checks passed')


if __name__=='__main__':
    main()
