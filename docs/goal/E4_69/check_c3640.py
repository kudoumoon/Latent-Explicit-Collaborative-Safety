"""Recompute the C36–40 tables offline, using Python's standard library."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

ROOT = Path(__file__).resolve().parent/'results'/'c36_40'


def require(test, label):
    if not test:
        raise ValueError(label)


def read(key):
    return json.loads((ROOT/(key+'.json')).read_bytes())


def records(path):
    with (ROOT/path).open() as src:
        for r in csv.DictReader(src):
            yield (r['scene'],r['history'],r['side'],r['prefix']),r


def verify():
    jobs = {r['job'][4:]:r for r in read('jobs')}
    require(len(jobs)==11 and {k for k,r in jobs.items() if r['exit']}==
            {'cross1','fused1','fused2'},'failure ledger')
    for n,job in enumerate(('cross2','coalition1','fused3','dropout1','shortlist1'),36):
        for f in ROOT.glob('c%d_*'%n):
            digest = jobs[job]['sha256'][f.name.split('_',1)[1]]
            require(hashlib.sha256(f.read_bytes()).hexdigest()==digest,f.name)
    for k in ['schedule.json','replay.json']:
        require(jobs['fused2']['sha256'][k]==jobs['fused3']['sha256'][k],'sealed replay')


def ranks():
    log = read('c36_ranking')
    early = log['early']
    keys = [log['keys'][i] for i in early]
    require(len(set(tuple(k[:2]) for k in keys))==len(keys)==152,'not pure length')
    parent = {(i,r['mode']):r for i,r in records('../c29_35/c30_cases.csv')}
    controls = {(i,r['mode']):r for i,r in records('../c22_28/c24_cases.csv')}
    for f,scene in enumerate(log['future']):
        for i,k in enumerate(keys):
            key = (scene,*map(str,k))
            a,b = [controls[key,m] for m in ('four','eight')]
            probe = parent[key,'combo']
            expected = [int(b['truth']=='PENETRATION'),
                        int(b['status']!='UNKNOWN')-int(a['status']!='UNKNOWN'),
                        int(probe['paid']=='4' and probe['status']!='UNKNOWN')]
            require(expected==log['labels'][f][i],'source labels')
    for task,group in log['results'].items():
        y = group['target']
        pairs = {k:[] for k in ('equal','cross','cross_same_history','pure_length')}
        dim = ['risk','more','probe'].index(task.split('_')[1])
        data = log['labels'][3:] if task.startswith('shift') else log['labels']
        require(all(y[i]==sum(f[i][dim] for f in data)/len(data)
                    for i in range(len(y))),'target')
        for fold in group['folds']:
            ids = [early.index(i) for i in fold['held']]
            require(not {keys[i][0]//36 for i in ids}.intersection(
                log['keys'][j][0]//36 for j in fold['train']),'split')
            for p in pairs.values():
                p.append([])
            for i in ids:
                for j in ids:
                    if y[i]<=y[j]:
                        continue
                    eq = keys[i][2]==keys[j][2]
                    pairs['equal' if eq else 'cross'][-1].append((i,j))
                    if not eq and keys[i][0]==keys[j][0]:
                        pairs['cross_same_history'][-1].append((i,j))
        for name,m in group['models'].items():
            p = m['predicted']
            for kind,groups in pairs.items():
                for f,ij in enumerate(groups):
                    gaps = [p[i]-p[j] for i,j in ij]
                    require([len(ij),sum(z>1e-10 for z in gaps),sum(abs(z)<=1e-10 for z in gaps)]
                            ==m['fold'][f][kind],task+name)
                total = m['total'][kind]
                n,w,t = [sum(f[kind][i] for f in m['fold']) for i in range(3)]
                require([n,w,t]==[total['n'],total['win'],total['tie']] and
                        total['micro']==((w+t/2)/n if n else None),'rank')


def retained():
    data = read('c37_ledger')
    summary = read('c37_summary')
    require(len(data)==177 and all(len(x['proofs'])==70 for x in data),'sets')
    require(sum(sum(x['valid']) for x in data)==5854,'valid')
    for r in data:
        for v,p in zip(r['valid'],r['proofs'],strict=True):
            require(v==(p[0]!='UNKNOWN') and (not v or p==r['baseline']),'retention')
    for arm,hits in summary['hits'].items():
        require(hits==[sum(x['valid'][x['choices'][arm]] for x in data
                           if x['key'][0]//36==g) for g in range(3)],arm)
    for i in {r['row'] for r in data}:
        a,b = [next(r for r in data if r['row']==i and r['scene']==s)
               for s in ('approach','reverse')]
        require(all(a[k]==b[k] for k in ('choices','first','second')),'prefix')


def panel():
    base = {k:r for k,r in records('../c22_28/c24_cases.csv') if r['mode']=='eight'}
    costs = read('c40_deadlines')
    for stage in ('c38','c40'):
        report = read(stage+'_summary')
        timing = read(stage+'_timing')
        cases = list(records(stage+'_cases.csv'))
        arms = read(stage+'_schedule')['arms']
        require(len(cases)==len(arms)*1134,'all arms')
        for name in arms:
            group = [(k,r) for k,r in cases if r['mode']==name]
            require({k for k,r in group}==set(base) and len(group)==1134,'keys')
            counts = Counter()
            for scene,models in report.items():
                rows = [r for k,r in group if k[0]==scene]
                check = Counter(r['truth']+'_'+r['status'] for r in rows)
                check.update(FREE_PASS=325,PENETRATION_REJECT=134)
                totals = models[name]
                require(check==Counter(totals['counts']) and
                        sum(int(r['paid']) for r in rows)==totals['paid'] and
                        sum(int(r['contact']) for r in rows)==totals['confirmed'],'decisions')
                counts.update(check)
            require(all(0<int(r['paid'])<=64 and float(r['brake'])>=-1e-9 and
                        base[k]['truth']==r['truth'] for k,r in group),'budget')
            changed = sum(any(r[z]!=base[k][z] for z in ('q','status','contact')) for k,r in group)
            c = costs[stage][name]
            p,n = [sum(t[k] for t in c.values()) for k in ('paid','calls')]
            late = [x for t in c.values() for x in t['late']]
            require([p,n,len(late)]==[sum(d[name]['all'][k] for d in timing.values())
                                  for k in ('paid','calls','overdue')] and
                    p==sum(int(r['paid']) for k,r in group),'costs')
            require(not any(counts[k] for k in ('PENETRATION_PASS','CONTACT_REJECT','FREE_REJECT')),
                    'false decision')
            yield dict(stage=stage,arm=name,changes=changed,late=len(late),
                       after_q=sum(x[-1] for x in late),columns=p,calls=n,price8=p+8*n,
                       with_start=p+416*3888,confirmed=sum(int(r['contact']) for k,r in group),
                       **{k:counts[k] for k in sorted(report['approach'][name]['counts'])})


def residential():
    for f,arms in read('c39_summary').items():
        for m,row in arms.items():
            require(row['paid']==(24 if f=='missing' else 16)*17*360*(32 if m=='core' else 64),m)
            for role in ('first','second','joint'):
                s = row[role]
                for width in (1,2):
                    z = s[str(width)]
                    require(z['robust']==sum(x>width for x in s['spans']) and
                            z['worst']==min(z['coverage']) and
                            z['coverage']==list(map(len,z['earliest'])),'dropout')


def main():
    verify()
    ranks()
    retained()
    residential()
    data = list(panel())
    require(len(data)==32 and sum(r['late'] for r in data)==3 and
            sum(r['after_q'] for r in data)==2,'timing exceptions')
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    dest = ROOT/'paper.csv'
    if sys.argv[1:]==['--export']:
        with dest.open('x') as f:
            f.write(stream.getvalue())
    require(dest.read_text()==stream.getvalue(),'paper table')
    print('C36–40 OK',len(data),'arms',sum(r['calls'] for r in data),'calls')


if __name__=='__main__':
    main()
