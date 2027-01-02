"""Verify public result links, denominators, cost caps and retained failed attempt."""
import csv
import hashlib
from collections import Counter
import json
from pathlib import Path


def check(valid, name):
    if not valid:
        raise ValueError(name)


def main():
    root = Path(__file__).parent/'results'
    rows = json.loads((root/'c1521_jobs.json').read_bytes())
    jobs = {r['job']:r for r in rows}
    check(len(rows)==len(jobs)==9 and [k for k,v in jobs.items() if v['exit']]==['e469extended1'],
          'failure ledger')
    check(jobs['e469extended1']['sha256']['replay.json']==
          '034c4010281646179521cb593b7deef71b9cd7dc5e3e1a065fc8a05cb5a928c3','regrade')
    def read(job, stem, name='summary.json'):
        data = (root/(stem+'.json')).read_bytes()
        check(hashlib.sha256(data).hexdigest()==jobs['e469'+job+'1']['sha256'][name],stem)
        return json.loads(data)
    c15 = read('contrast','contrast')
    c20 = read('pace','pace')
    changes = read('pace','effects','effects.json')
    for side,n in [('primary',20),('reverse',652)]:
        for m in ['single','pair']:
            a,b = c15[side]['all']['raw_'+m],c20[side]['all']['uniform_'+m]
            d = changes[side]['uniform_'+m]
            after = c20[side]['all']['pace_uniform_'+m]
            check(a['n']==n and a['miss']==b['miss'] and a['free_fp']==b['free_fp'],'P0')
            check(b['miss']-after['miss']==d['danger']['add']-d['danger']['lose'],'alerts')
            check(after['free_fp']-b['free_fp']==d['free']['add']-d['free']['lose'],'legal')
    for tag,stem,size in [('renew','renewal',3),('recount','extended',5),
                          ('late','late',6),('adaptive','adaptive',6),('bounded','bounded',6)]:
        report = read(tag,stem)
        check(len(report)==size,stem)
        for scene,arms in report.items():
            for r in arms.values():
                c = r['counts']
                check(sum(c.values())==648 and r['paid']<=189*64,scene)
                check(c['PENETRATION_PASS']==c['FREE_REJECT']==c['CONTACT_REJECT']==0,scene)
                check(r['confirmed']<=c['CONTACT_PASS'],scene)
                check(r.get('minimum_brake',r.get('brake_min'))>=-.001,scene)
    arms = [r['bounded'] for r in report.values()]
    check(sum(r['paid'] for r in arms)==38712,'billing')
    for key,num in [('PENETRATION_REJECT',1407),('FREE_PASS',2362),
                    ('CONTACT_PASS',60),('CONTACT_UNKNOWN',59)]:
        check(sum(r['counts'][key] for r in arms)==num,key)
    path = root/'c21_cases.csv'
    check(hashlib.sha256(path.read_bytes()).hexdigest()==jobs['e469bounded1']['sha256']['cases.csv'],
          'C21 rows')
    with path.open() as f:
        entries = list(csv.DictReader(f))
    check(len(entries)==7938,'C21 length')
    for scene,arms in report.items():
        known = None
        for key,result in arms.items():
            group = [r for r in entries if r['scene']==scene and r['mode']==key]
            ids = {(r['history'],r['side'],r['prefix'],r['truth']) for r in group}
            check(len(ids)==len(group)==189 and (known is None or ids==known),'paired')
            known = ids
            check(sum(int(r['paid']) for r in group)==result['paid'],'fees')
            check(sum(int(r['contact']) for r in group)==result['confirmed'],'contacts')
            check(min(float(r['brake']) for r in group)>=-.001,'brake')
            cases = Counter(r['truth']+'_'+r['status'] for r in group)
            residual = {k:n-cases[k] for k,n in result['counts'].items()}
            check(min(residual.values())>=0 and sum(residual.values())==459,'initial decision')
            if key=='regular':
                for peer in arms.values():
                    check(peer['counts'].keys()==result['counts'].keys(),'categories')
            if key==next(iter(arms)):
                first = residual
            check(residual==first,'initial consistency')
    print('C15-C21 public receipts agree. Six correlated branches, no independent test.')


if __name__=='__main__':
    main()
