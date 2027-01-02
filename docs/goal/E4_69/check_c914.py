"""Reconcile published summaries with private run checksums, counts and contradictions."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).parent/'results'


def check(ok, field):
    if not ok:
        raise ValueError(field)


def main():
    jobs = json.loads((root/'c914_jobs.json').read_bytes())
    index = {r['job']:r for r in jobs}
    check(len(index)==len(jobs)==14 and [k for k,v in index.items() if v['exit']] == ['e469axes1'],
          'retain failed calibration')

    def read(job, stem, prop='summary'):
        b = (root/(stem+'.json')).read_bytes()
        check(hashlib.sha256(b).hexdigest()==index['e469'+job+'1']['sha256'][prop+'.json'],stem)
        return json.loads(b)

    home = read('grade','home')
    native = read('native','native')
    joint = read('joint','joint')
    for panel in ('all','matched','missing'):
        for name, v in native[panel].items():
            prev = home[panel+'_original'][name]
            delta = v['change_vs_augmented']
            check(prev['miss']-v['miss']==delta['added_tp']-delta['lost_tp'], 'matched alarms')
            check(v['n']==v['danger']+v['free']+v['contact'],'labels')
    for group in joint.values():
        for r in group.values():
            check(r['n']==162 and r['budget']['25'][0]==42,'matched')
            for fee,a in r['f3'].items():
                check(a['points']==417*int(fee)*a['slots'] and a['slots']==12,'cost')
                check(0<=a['sync_new']<=a['sync']<=a['dangers']<=a['slots'],'credits')
    p0 = read('p0fit','p0_home')
    pair = read('pair','pair')
    uniform = read('uniform','uniform')
    alias = read('uniform','alias','alias')
    for side,n,groups in [('primary',20,3),('reverse',652,110)]:
        for table in (p0,pair,uniform):
            for name,row in table[side]['all'].items():
                eq = table[side]['equal_motion'][name]
                check(row['n']==n and row['danger']*2==n and eq['groups']==groups,'lock')
                check(eq['all_four_ranks']<=min(eq['both_actions'],eq['both_histories']),'grid')
        for row in alias[side].values():
            check(row['same_z']+row['extra']==row['same_both'],'alias partition')
    check([sum(x[m]['same_both'] for x in alias.values())
           for m in ('late','uniform','full')]==[69,0,0], 'aliases')
    print('C9-C14: 14 jobs including 1 retained failed attempt, 7 linked summaries verified')


if __name__ == '__main__':
    main()
