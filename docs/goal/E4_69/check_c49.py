"""Reconcile the public C49 aggregate counts and the private job's digest."""
from pathlib import Path
import hashlib
import json


def check(ok, why):
    if not ok:
        raise ValueError(why)


base = Path(__file__).resolve().parent/'results'/'c49'
jobs = json.loads((base/'jobs.json').read_bytes())
check(len(jobs) == 2 and all(j['exit'] == 0 for j in jobs), 'archive')
data = (base/'c49_lineage.json').read_bytes()
check(hashlib.sha256(data).hexdigest() == next(j for j in jobs if j['job']=='e469lineage1')
      ['sha256']['lineage.json'], 'lineage digest')
lineage = json.loads(data)
scope = json.loads((base/'scope.json').read_bytes())
steps = [lineage['original']]+[s['remaining'] for s in lineage['stages']]
for key, expected in {
    'all_ids': [(1700,128),(1306,126),(1260,91),(1243,74),(1243,74)],
    'p1_main': [(192,61),(109,59),(63,24),(46,7),(46,7)],
    'eleven': [(80,47),(56,45),(10,10),(0,0),(0,0)]
}.items():
    for step, pair in zip(steps, expected, strict=True):
        r = step[key]
        check(pair == (r['n'],r['blocks']) and sum(r['protocols'].values()) ==
              r['n'] == sum(r['sources'].values()), key)
check(scope['full'] == {'development':10,'compatibility':43,'compatibility+braking':14,
                        'braking':13}, 'direct contacts')
check(scope['remaining'] == sum(v for *_,v in scope['patterns']) == 46, 'groups')
check(sum(v for _,_,k,v in scope['patterns'] if k=='独立性') == 13 and
      (scope['blocks'],scope['linked']) == (6,21), 'scope')
print('C49 aggregate reconciliation OK')
