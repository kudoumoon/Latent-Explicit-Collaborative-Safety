"""Verify public provenance, case-level evidence and budgets without private research assets."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]/'experiments'/'E4_67C26_update'


def check(value, reason):
    if not value:
        raise ValueError(reason)


def read(name):
    return json.loads((HERE/name).read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def table(name):
    with (HERE/name).open() as source:
        return list(csv.DictReader(source,delimiter='\t' if name.endswith('.tsv') else ','))


def provenance():
    files = {p.name for p in HERE.iterdir() if p.is_file() and p.name != 'public.sha256'}
    for line in (HERE/'public.sha256').read_text().splitlines():
        pin,name = line.split(maxsplit=1)
        files.remove(name)
        check(sha(HERE/name)==pin,name)
    check(not files,'missing manifest entries')
    runs,commands = table('runs.csv'),table('commands.tsv')
    pins = {r['task']:r['receipt'] for r in runs}
    check(len(pins)==len(runs)==len(commands)==23,'runs')
    failures = {r['task'] for r in runs if r['exit']!='0'}
    check(failures=={'c26a1','c26a2','c26raw1'},'failure disclosure')
    trained = 0
    for run,cmd in zip(runs,commands):
        name = run['task']
        check(cmd['task']==name and run['start_utc']<=run['end_utc'] and len(run['commit'])==40,name)
        if name in failures or cmd['module']=='test':
            check(not pins[name], 'failed or regression receipt')
            continue
        path = HERE/(name+'.receipt.json')
        check(sha(path)==pins[name],name)
        meta = read(path)
        if 'script' in meta:
            check(sha(SRC/(cmd['module']+'.py'))==meta['script'],'module '+name)
        if 'summary' in meta:
            check(sha(HERE/(name+'.json'))==meta['summary'],name)
        for mode in ('training','fits'):
            if mode not in meta or not (HERE/(name+'.train.json')).exists():
                continue
            log = HERE/(name+'.train.json')
            check(sha(log)==meta[mode],name)
            for item in read(log).values():
                check(len(item['weights'])==64 and item['epochs']==len(item['losses'])==24,name)
                trained += 1
    check(trained==21,'reader checkpoints')
    r = read('c26reval1.receipt.json')
    check(sha(HERE/'c26raw1.seal.json')==r['seal'] and r['corrected']==sha(SRC/'raw.py'),'V11 repair')
    for key in ('predictions','weights'):
        check(read('c26raw1.seal.json')[key]==r[key],'sealed R')
    for seed, job in enumerate(('c26a1b','c26a2b','c26a3'),1):
        tag = 'c26score'+str(seed)
        check(read(tag+'.receipt.json')['trained']==pins[job],'seed')
        report = read(tag+'.json')
        check((report['direct'],report['actions'],report['requests'])==(369,352,1408),'CF')
        check(report['arms']['C24']['within']['joint']==235 and
              report['arms']['early_set']['within']['joint']==[245,200,188][seed-1],'CF paired')
    check(read('c26eval1.receipt.json')['trained']==pins['c26seg1'],'prefix')
    check(read('c26demo1.receipt.json')['evaluation']==pins['c26eval1'],'service')
    check(read('c26credit1.receipt.json')['physical_checks_passed'],'D3 failure')


def requests():
    report = read('c26demo1.json')
    entries = table('requests.csv')
    check(len(entries)==2016,'movement count')
    for mode in ('self','center'):
        rows = [r for r in entries if r['mode']==mode]
        check(len(rows)==len({(r['history'],r['side'],r['length']) for r in rows})==1008,'movement keys')
        ref = report['tables'][mode+'_prefix_none_union']
        for r in rows:
            paid = int(r['paid'])
            check(0<=paid<=1+(mode=='center'),'cost')
            hit = False
            for j in (1,2):
                count = r['points'+str(j)]
                check(bool(count)==(paid>=j) and not(hit and count),'paid point')
                hit |= bool(count) and int(count)>0
            check(r['final']==('REJECT' if hit else r['initial']),'physical authority')
            check((r['final']=='REJECT')==(r['truth']=='PENETRATION'),'C5 decision')
        check(sum(int(r['paid']) for r in rows)==ref['total']==(326 if mode=='self' else 812),'tiles')
        check(sum(r['final']!=r['initial'] for r in rows)==ref['fixed']==28,'C5 recoveries')
    rows = table('retention.csv')
    check(len(rows)==1008,'retention')
    for tag in ('early','early_current','C16_RGB'):
        for j,k in enumerate((4,6,8)):
            v = read('c26mem1.json')[tag]['ordered']['0_'+str(j)]
            rejected = sum(r['final_'+str(k)+'dm']=='REJECT' for r in rows if r['arm']==tag)
            check(rejected==v['table']['PENETRATION_REJECT'],'retention decision')
    for stage in ('self','center'):
        for v in read('c26cross1.json')[stage]['scenarios'].values():
            check(sum(f['calls'] for f in v['families'])==v['variable'] and
                  v['unsafe_pass']+v['fixed']==28 and v['normal_pass']==612,'cross')


def interventions():
    rows = table('interventions.csv')
    check(len(rows)==96 and all(int(r['top'])==1 for r in rows),'paired siblings')
    for way,sign in (('remove',-1),('add',1)):
        stats = read('c26transfer1.json')['all'][way]
        def delta(r,k):
            return sign*(float(r[way+'_'+k])-float(r[way+'_base']))
        check(sum(delta(r,'target')>max(abs(delta(r,'control')),float(r[way+'_short_delta']))
                  for r in rows)==stats['selective'],'paired controls')
        for key,arm in stats['arms'].items():
            changes = [delta(r,key) for r in rows]
            check(sum(v>0 for v in changes)==arm['correct_delta'] and
                  math.isclose(sum(changes)/96,arm['mean_logit'],abs_tol=1e-10),'effect')
            switched = sum(sign*((float(r[way+'_'+key])>=0)-(float(r[way+'_base'])>=0))>0 for r in rows)
            check(switched==arm['changed_correct'],'direction')


def event_checks():
    rows = table('interventions.csv')
    run = {(int(r['history']),int(r['side']),float(r['length'])):r for r in table('requests.csv')
           if r['mode']=='self'}
    for removal,expected in [(True,(60,60,0,0,2,26)),(False,(1,0,30,29,0,0))]:
        cohort = [r for r in rows if (int(r['block'])%7==0)==removal]
        check(len(cohort)==(60 if removal else 36),'event count')
        result = []
        for key in ('H','geometry','target'):
            for x,sign in (('remove',-1),('add',1)):
                total = sum(sign*((float(r[x+'_'+key])>=0)-(float(r[x+'_base'])>=0))>0 for r in cohort)
                result.append(total)
        check(tuple(result)==expected,'event swaps')
        if not removal:
            for r in cohort:
                i,j,a = (int(r[k]) for k in ('block','clear_or_contact','side'))
                length = float(r['metres'])
                check(i==j+5+a and run[i,a,length]['truth']=='PENETRATION'
                      and run[j,a,length]['truth'] in ('FREE','CONTACT'),'move alignment')
        if removal:
            for r in cohort:
                i,j,a = (int(r[k]) for k in ('block','clear_or_contact','side'))
                check(j==i+1+a,'event IDs')
                u,v,w = (run[h,a,float(r['metres'])] for h in (i,j,j+2))
                check(u['truth']==w['truth']=='PENETRATION' and v['truth']!='PENETRATION',
                      'color control alignment')
                check(float(u['p'])>=.5 and float(w['p'])>=.5>float(v['p']),'color control')


def clock():
    results = read('c26credit1.json')
    rows = table('continuation.csv')
    check(len(rows)==214 and not results['issues'],'D3 size')
    for scene,info in results['results'].items():
        branch = [r for r in rows if r['branch']==scene]
        check(len(branch)==info['licensed'],'licenses')
        for arm,v in info['policies'].items():
            cost = sum(int(r[arm+'_paid']) for r in branch)
            check(cost==v['second_columns'] and cost+648*416+189*64==v['columns'],'columns')
            check(sum(r[arm+'_state']=='PASS' for r in branch)==v['second_pass'],'grants')
            if arm in results['shared']:
                balance = 0
                for step,r in enumerate(sorted(branch,key=lambda r:int(r[arm+'_step']))):
                    bill = int(r[arm+'_paid'])
                    check(0<bill<=16 and balance==int(r[arm+'_before']) and
                          step==int(r[arm+'_step']),'order')
                    balance += 12-bill
                    check(balance>=0 and balance==int(r[arm+'_after']),'credit')
        check(all(r['plan12_state']==r['prefix12_state'] and r['plan16_state']==r['prefix16_state']
                  for r in branch),'hard cap')


if __name__ == '__main__':
    provenance()
    requests()
    interventions()
    event_checks()
    clock()
    print('C26 OK | 23 runs including 3 failed | 21 neural checkpoints | 96 paired interventions')
    print('2016 requests | 1008 retention records | 214 licensed follow-ups')
