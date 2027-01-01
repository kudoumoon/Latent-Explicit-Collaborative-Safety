"""M77. Audit counts, grouped scores, sensitivity and fitting receipts."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
from check_reference import data, lineage, receipt, RESULTS, require
from check_event_field import close, summary


def evaluate(p):
    r=p['report']
    census=json.loads((RESULTS/'M77_counts.json').read_bytes())
    require(census['site']==p['site'] and (p['known'],p['unknown'])==(137468,742),'census')
    lookup={k:n for k,n,_ in census['counts']}
    require(p['known']+p['unknown']==4065*34 and lookup['unknown']==742,'unknown')
    require(len(p['fits'])==8 and len(r)==11,'arms')
    for fit in p['fits'].values():
        require(len(fit)==4 and all(row[1]<1.e-6 for row in fit),'optimization')
    for k,row in r.items():
        total=row['all']
        require(total[0]==137468 and total[4]==5160 and
                [x[0] for x in row['classes']]==[lookup[l] for l in ('N/N','P/N','N/P','P/P')],k)
        for fields in (row['groups'],row['classes'],row['fixed']):
            offset=int(fields is row['groups'])
            actual=[sum(items) for items in zip(*(u[offset:] for u in fields))]
            close([x/total[0] for x in total],[x/total[0] for x in actual])
        require([u[0] for u in row['groups']]==list(range(11)),'group')
        require(len(row['opposite'])==200 and len(set(u[1] for u in row['opposite']))==6,'opposite')
        tri=[sum(items) for items in zip(*row['triads'])]
        require(tri[1]==5100 and tri[4]==430,'triangles')
        orig=row['original']
        stat=[mean(v[j]/v[1] for v in row['groups']) for j in (2,3,4)]
        def fmt(x):
            return round(x,6)
        print(k,'asset equal triad/conditional direction',
              fmt(mean((u[2]+.5*u[3])/u[1] for u in row['triads'])),
              fmt(mean((u[6]+.5*u[7])/u[5] for u in row['groups'])))
        print(k,*(fmt(x/total[0]) for x in total[1:4]),*[fmt(v) for v in stat],
              'direction, ties, called, flip-hit',total[5:], 'triangle',tri[2:4],tri[5:],
              'both signs',sum(i==a and j==b for _,_,i,j,a,b in row['opposite']),
              'original',orig[0],fmt(orig[1]/orig[0]),fmt(orig[2]/orig[0]))
    for k in r:
        if k=='joint':
            continue
        pairs=list(zip(r[k]['groups'],r['joint']['groups']))
        diffs=[]
        for j in (2,3):
            x=[a[j]/a[1]-b[j]/b[1] for a,b in pairs]
            val=summary(x,range(11))
            diffs.append([round(val[i],7) for i in (1,4,6,7)])
        print(k,*diffs)
    for k in ('independent','joint','product','off','geometry','rgbd'):
        print(k,'NN,PN,NP,PP',
              *[(round(v[2]/v[0],5),v[7]) for v in r[k]['classes']],
              'fixed',*[(v[0],round(v[2]/v[0],6) if v[0] else None) for v in r[k]['fixed']])
    for a,b in zip(r['joint']['groups'],r['independent']['groups']):
        print('component, changes, delta correct flips, delta false flips',a[0],a[5],a[9]-b[9],
              a[8]-a[9]-b[8]+b[9])
    for a,b in zip(r['joint']['groups'],r['product']['groups']):
        close([a[4],a[2]-b[2]],[b[4],a[3]-b[3]])
    print('availability',p['availability'],'hard comparison',p['normal'])


def main():
    job='pairchange2'
    require(receipt('pairchange1')['exit']==1 and receipt('test91')['exit']==0,'retained retry')
    p=data(job)
    lineage(p,inputs='expand1',site='site1',core='scaledcore1',cache='scaleobs1',taps='taps1')
    require(receipt(job)['hashes']['paired.npz']==p['files']['paired.npz'],'artifact')
    require(receipt('test92')['exit']==0 and receipt('test92')['commit']==receipt(job)['commit'],'regression')
    program=Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/pair_consequence.py'
    require(sha256(program.read_bytes()).hexdigest()==p['script'],'program')
    audit=json.loads((RESULTS/'M77_replay.json').read_bytes())
    require(audit['files']==p['files'],'private archive')
    for name,(n,loss,flip,correct) in audit['scores'].items():
        v=p['report'][name]['all']
        close([n,loss,flip,correct],[v[0],v[1]/n,v[2]/n,v[5]])
    for name,parts in audit['changes'].items():
        for j,label in enumerate(('all','original')):
            a,b,c,d=parts[4*j:4*j+4]
            base=p['report'][name][label]
            new=p['report']['joint'][label]
            require(new[8]-base[8]==a[0]-b[0] and
                    new[7]-new[8]-base[7]+base[8]==d[0]-c[0],'changes')
            for n,(cnt,groups,eg) in enumerate((a,b,c,d)):
                require(0<=groups<=cnt and bool(eg)==bool(cnt),'example count')
                if eg:
                    _,h,k,site,action,truth,left,right=eg
                    active=truth in (1,2)
                    require(active==(n<2) and (j==0 or action==0) and h//3==k//3 and
                            0<=site<1560,'example')
                    before=right[1]+right[2]>=.5
                    after=left[1]+left[2]>=.5
                    require(after!=before and (after==active)==(n%2==0),'flip')
            print('gain/loss change and stable',name,label,*[x[0] for x in (a,b,c,d)])
    evaluate(p)
    print('M77 public checks passed')


if __name__=='__main__':
    main()
