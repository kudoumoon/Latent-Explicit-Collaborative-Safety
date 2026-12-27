"""Check public C13 receipt and aggregate consistency. No access to private data."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, field):
    if not condition:
        raise ValueError(field)


def verify():
    tasks, data = {}, {}
    plans = ('preflight', 'blind probe scoring', 'renew', 'physical sampling physical',
             'effects', 'schedule schedule schedule schedule', 'history history history',
             'equal', 'matched')
    for phase, protocols in zip('ABCDEFGHI', plans):
        path = ROOT/phase
        with (path/'runs.csv').open() as f:
            jobs = list(csv.DictReader(f))
        check(len(jobs) == len(protocols.split()), phase)
        for job, plan in zip(jobs, protocols.split()):
            check(job['task'] not in tasks and job['device'] == 'cpu', 'ledger')
            tasks[job['task']] = int(job['exit'])
            check(hashlib.sha256((ROOT/(plan+'.md')).read_bytes()).hexdigest()
                  == job['protocol_sha256'], 'plan '+phase)
        data[phase] = json.loads((path/'summary.json').read_bytes())
    check(len(tasks) == 18 and {k: n for k, n in tasks.items() if n} == {'ct27actor1': 1},
          'failure ledger')
    a, b, c, d, e, f, g, h, i = (data[k] for k in 'ABCDEFGHI')
    check(a['paired']['common_terminal'] == 86 and a['paired']['first_after_half'] == 65
          and a['paired']['neither'] == c['strata']['neither']['n'] == 84, 'pairs')
    q = d['paired']['all']
    check(q['after_half'] == q['first_actor_block']['penetrating'] == 180
          and q['first_actor_free']['clear'] == 179 and q['both_certified'] == 179, 'clock')
    check(len(b['models']) == 85 and len(e['models']) == 26, 'risk inventory')
    for k, model in b['models'].items():
        for p, n in [('within', 856), ('across', 180)]:
            s = model[p]
            check(s['ordered']+s['wrong']+s['tie'] == n, k)
        s = model['main']
        check(s['primary']+s['tie']+s['loss'] == 415, k)
    for k, model in e['models'].items():
        for name in ('within', 'across'):
            s = model[name]['direct']
            check(s['before']+s['gain']-s['loss'] == s['after']
                  == b['models'][k][name]['ordered'], k)
    t = f['counts']['population']
    check(sum(sum(row) for row in t['main']) == 2947
          and t['main'][0][1] == 13 and t['main'][1][0] == 0
          and t['CONTACT'][0][1] == t['CONTACT'][1][0] == 3, 'profiles')
    count = 0
    for mode, upper in [('certificate', 84), ('nearby', 83)]:
        rows = i[mode]
        check(len(h[mode]) == 64 and rows['matched']['coverage']['grid']['hits'] == upper
              and rows['matched_missing']['coverage']['grid']['hits'] == 37, 'grid bound')
        for key, n in [('all', 228), ('all_missing', 86), ('matched', 111),
                       ('matched_missing', 50)]:
            group = rows[key]
            totals = group['coverage']
            for k, value in totals.items():
                check(value['n'] == n and sum(value['roles']) == value['hits']
                      and value['hits'] <= totals['grid']['hits'] <= group['rigid'], k)
                if key.startswith('all'):
                    src = h if '__' in k else g
                    pop = 'BLOCK' if key == 'all' else 'absent'
                    check(value['hits'] == src[mode][k][pop]['hits'], k)
                else:
                    check(value['roles'][1] == 0, k)
            for k, comparisons in group.get('vs', {}).items():
                for other, row in comparisons.items():
                    u, v = totals[k], totals[other]
                    check(row['gained']+row['both'] == u['hits']
                          and row['lost']+row['both'] == v['hits']
                          and math.isclose(row['macro'], u['macro']-v['macro'],
                                           abs_tol=1e-12), k)
                    count += 1
    check(count == 600, 'paired contrasts')
    print('C13 A-I OK: 18 tasks including 1 failure, 600 paired coverage contrasts')


if __name__ == '__main__':
    verify()
