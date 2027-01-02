"""Offline arithmetic checks for C29–35. Python stdlib only."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).parent/'results'/'c29_35'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((ROOT/name).read_bytes())


def load(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return (r['scene'],r['history'],r['side'],r['prefix'])


def main():
    jobs = {r['job']:r for r in read('jobs.json')}
    require(len(jobs)==9 and not any(r['exit'] for r in jobs.values()),'job exits')
    mapping = {29:'gain',30:'pulse',31:'retain',32:'strips',33:'receipts',34:'value',35:'bands'}
    for stage,job in mapping.items():
        for file in ROOT.glob('c%d_*'%stage):
            digest = jobs['e469'+job+'1']['sha256'][file.name.split('_',1)[1]]
            require(hashlib.sha256(file.read_bytes()).hexdigest()==digest,file.name)
    old = load('../c22_28/c24_cases.csv')
    base = {key(r):r for r in old if r['mode']=='eight'}
    narrow = {key(r):r for r in old if r['mode']=='four'}
    require(len(base)==len(narrow)==1134,'C24')
    sealed = read('c29_sealed.json')
    summary = read('c29_summary.json')
    for group,plans in sealed['groups'].items():
        for name,choice in plans['decisions'].items():
            arms = summary['results'][group]['results'][name]['scenes']
            for scene,data in arms.items():
                ids = [(scene,*map(str,k)) for k in sealed['keys']]
                selected = [(base if c else narrow)[i] for c,i in zip(choice,ids,strict=True)]
                require(sum(int(r['paid']) for r in selected)==data['paid'] and
                        Counter(r['truth']+'_'+r['status'] for r in selected)==data['counts'],name)
    timing = read('c33_timing.json')
    pulse = read('c30_summary.json')
    rows = load('c30_cases.csv')
    changed = Counter()
    for scene,arms in pulse.items():
        for arm,data in arms.items():
            sub = [r for r in rows if r['mode']==arm and r['scene']==scene]
            require(len({key(r) for r in sub})==len(sub)==189,'replay')
            counts = Counter(r['truth']+'_'+r['status'] for r in sub)
            counts.update(FREE_PASS=325,PENETRATION_REJECT=134)
            bill = timing[scene][arm]['all']
            require(counts==Counter(data['counts']) and bill['overdue']==0 and
                    bill['paid']==data['paid']==sum(int(r['paid']) for r in sub),'billing')
            for r in sub:
                old = base[key(r)]
                require(float(r['brake'])>=-1.e-9 and 0<int(r['paid'])<=64,'braking')
                if arm=='base':
                    require(dict(r,mode='eight')==old,'C24 parity')
                if arm not in ('trim','short','only4','only8'):
                    require(all(r[k]==old[k] for k in ('status','contact','truth','q')),'loss')
                if r['status']!=old['status']:
                    changed[arm] += 1
    require(changed==dict(trim=60,short=61,only4=196,only8=177),'decision changes')
    cache = load('c31_cases.csv')
    require(len(cache)==177*19,'cache ledger')
    for arm,r in read('c31_summary.json')['modes'].items():
        sub = [x for x in cache if x['mode']==arm]
        require(len(sub)==177 and all(sum(int(x[k]) for x in sub)==r[k]
                                      for k in ('paid','lost','gained','lost_contact')),arm)
    report = read('c34_summary.json')
    require(report['keys']==sealed['keys'] and report['early']==sealed['early'],'C34 rows')
    fees = report['fees']
    for arm,branches in fees.items():
        for scene,receipts in zip(report['scenes'],branches,strict=True):
            x = timing[scene][arm]['all']
            require([sum(q) for q in zip(*receipts)]==[x['paid'],x['calls'],0],'ledger')
    for case,x in report['results'].items():
        b,price = case.split('_')
        a = 'base' if b=='offer4' else 'recent'
        for name,v in x['policies'].items():
            ids = set(v['offer'])
            require(ids<=set(report['early']),'early only')
            paid = [fees[b if i in ids else a][j][i] for j in range(6) for i in range(189)]
            size,calls,late = map(sum,zip(*paid))
            require([size,calls,late,size+int(price)*calls]==
                    [v[k] for k in ('paid','calls','late','cost')],name)
    old = read('c32_summary.json')
    new = read('c35_summary.json')
    for fold,group in new.items():
        require(all(group[k]==v for k,v in old[fold].items()),'residential controls')
        require(all(v['block']==8 and v['n']==16 and v['paid']==16*17*360*(
            32 if k=='core' else 64) for k,v in group.items()),'residential cohort')
    print('C29–35 OK')


if __name__=='__main__':
    main()
