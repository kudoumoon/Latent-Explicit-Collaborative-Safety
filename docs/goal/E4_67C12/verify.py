"""Sanity-check the published diagnostic tables without access to private records."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify():
    tasks = {}
    tables = {}
    for phase, plan in zip('BCDEF', ['preflight', 'preflight', 'paired_plan',
                                     'source_plan', 'rank_plan']):
        directory = ROOT/phase
        with (directory/'runs.csv').open() as f:
            for r in csv.DictReader(f):
                require(r['task'] not in tasks and r['device'] == 'cpu', 'registration')
                tasks[r['task']] = int(r['exit'])
                require(hashlib.sha256((ROOT/(plan+'.md')).read_bytes()).hexdigest()
                        == r['protocol_sha256'], 'protocol '+phase)
        tables[phase] = json.loads((directory/'summary.json').read_bytes())
    require(len(tasks) == 7 and {t: n for t, n in tasks.items() if n} == {'cz27contrast1': 1},
            'failure ledger')
    b, c, d, e, f = (tables[p] for p in 'BCDEF')
    require(c['requests']['all']['unseen_gap'] == c['requests']['all']['applicable'] == 366,
            'origin')
    totals = c['totals']
    require(totals['nonempty'] == 7938 and totals['actual']['full'] ==
            totals['recent']['full'] == [0, 0], 'new cells')
    require(totals['union']['full'] == [723, 723] and sum(totals['v3'].values()) == 8402,
            'coverage and V3 decisions')
    free = c['life']['protocol']['counterfactual']['FREE']
    for field, expected in [('age', (74917, 34)), ('management', (0, 191))]:
        losses = [a+z for a, z in zip(free['action_start'][field], free['action_extra'][field])]
        require((losses[1], losses[4]) == expected and sum(losses) == sum(expected), field)
    for k in ('joint_H_1051', 'joint_H_2027'):
        for panel, n in [('within', 856), ('across', 180), ('main', 415)]:
            m = b[k][panel]
            require(sum(m['partition'].values()) == n == sum(m['G'].values()), 'contrasts')
            require(m['G']['plus']+m['add_to_G']['gain']-m['add_to_G']['loss'] ==
                    m['final']['plus'], 'net effect')
            if panel == 'within':
                print(k, 'within', m['G']['plus'], '->', m['final']['plus'], '/', n)
                continue
            key = k+'_'+panel
            r = d[k][panel]
            require(r['population']['n'] == n and r['by_component']['total']['plus']
                    == m['partition']['right'], 'D')
            require(e[key]['equal']['n'] == r['identical_votes']['all_equal'], 'E')
            require(f[key]['active']['n'] == r['symmetric']['xor_active'], 'F')
            for arm in ['i', 'j', 'mean']:
                require(sum(f[key]['all'][arm][j] for j in
                            ('both', 'rank_only', 'count_only', 'neither')) == n, arm)
        require(d[k]['across']['v3']['11']['n'] == e['geometry']['n']
                == f['geometry']['double']['n'] == 94, 'both reject')
    q = f['geometry']['double']
    require(q['later'] == q['present'][1][1] == 86 and q['common_start'] == 0,
            'terminal measurements')
    print('Public totals and protocol hashes checked. Raw/private evidence not replayed.')


if __name__ == '__main__':
    verify()
