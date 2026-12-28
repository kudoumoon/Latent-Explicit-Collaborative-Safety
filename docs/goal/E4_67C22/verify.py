"""Reconcile C22 public receipts and counts. No simulator, weights or test set needed."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENES = ('inward', 'fixed', 'outward')
TOTALS = ((322, 325, 1), (223, 366, 59), (134, 514, 0))


def check(condition, key):
    if not condition:
        raise ValueError(key)


def receipts():
    tasks = ['cs28' + k for k in 'a1 b1 l1 l2 c1 a2 d1 d2 c2 d3'.split()]
    failures = {'cs28d1', 'cs28l1'}
    names = {'runs.csv', 'commands.tsv'} | {k + '.json' for k in tasks if k not in failures}
    for line in (ROOT / 'public.sha256').read_text().splitlines():
        digest, name = line.split()
        names.remove(name)
        check(digest == hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), name)
    check(not names, names)
    commands = (ROOT / 'commands.tsv').read_text().splitlines()
    check([s.split('\t')[0] for s in commands] == tasks, 'commands')
    rows = list(csv.DictReader((ROOT / 'runs.csv').read_text().splitlines()))
    check([r['task'] for r in rows] == tasks and len({r['run'] for r in rows}) == 10, 'runs')
    for row in rows:
        failed = row['task'] in failures
        check(row['exit'] == ('1' if failed else '0'), row['task'])
        check(row['evidence'] == ('log' if failed else 'done.json'), row['task'])
        check(row['start_utc'] <= row['end_utc'] and row['device'] == 'cpu', row['task'])
    return {k[4:]: json.loads((ROOT / (k + '.json')).read_bytes()) for k in tasks if k not in failures}


def learn(data):
    for run, key, expected in [('a1', 'C17', (613, 94, 3, 3, 0, 68, 19)),
                               ('a1', 'H', (601, 120, 2, 5, 0, 42, 22)),
                               ('a2', 'H', (593, 115, 3, 5, 1, 42, 20))]:
        a = data[run]
        risk = a['risk'][key]
        reverse = a['joint']['reverse']
        hit = a['budget'][key]['sources'][key]
        check((reverse['n'], reverse['ceiling'], hit['requests'], hit['hit']) == (13, 8, 1408, 23), key)
        for axis, n in [('within', 856), ('across', 180)]:
            check(sum(risk[axis][k] for k in ('ordered', 'wrong', 'tie')) == n, axis)
        check((risk['within']['ordered'], risk['across']['ordered'],
               *(reverse[key][k] for k in ('ordered', 'proof', 'joint')),
               risk['absolute']['alarms']['dynamic'], hit['without_alarm']) == expected, (run, key))
    check(data['a2']['joint']['reverse']['H']['absolute_joint'] == 0, 'alarm')
    check(data['a2']['danger']['H']['pending_unavailable']['alarm'] == 0, 'unobserved')
    cross = data['l2']['cross']
    check([cross[i][j]['hits'] for i, j in [('B15', 'B33'), ('B15', 'geometry'), ('C4', 'C4')]]
          == [33, 33, 39], 'layers')


def counts(t, scene, certified=True):
    for label, n in zip(('PENETRATION', 'FREE', 'CONTACT'), TOTALS[SCENES.index(scene)]):
        check(sum(t[label + '_' + k] for k in ('PASS', 'REJECT', 'UNKNOWN')) == n, (scene, label))
    if certified:
        check(not any(t[k] for k in ('PENETRATION_PASS', 'FREE_REJECT', 'CONTACT_REJECT')), scene)
    return t['FREE_PASS'], t['PENETRATION_REJECT'], sum(v for k, v in t.items() if k.endswith('_UNKNOWN'))


def motion(data):
    for k, base in data['b1']['baseline'].items():
        for s in SCENES:
            row = counts(base[s], s, k == 'initial')
            if k == 'initial':
                check(row == (325, 134, 189), s)
    b, c, cross, d, spaced = (data[k]['policies'] for k in ('b1', 'c1', 'c2', 'd2', 'd3'))
    check([len(x) for x in (b, c, cross, d, spaced)] == [11, 44, 12, 16, 16], 'coverage')
    for arm in [*b.values(), *c.values()]:
        for s in SCENES:
            row = arm['branches'][s]
            counts(row['table'], s)
            check(row['counts']['unsafe_actual'] == 0, s)
    for k, arm in cross.items():
        for s in SCENES:
            table = arm[s]['tables']
            passes = [[counts(t, s)[0] for t in plan] for plan in table]
            check(passes == arm[s]['passes'], (k, s))
            check(passes[1][1] - passes[1][0] - passes[0][1] + passes[0][0] == arm[s]['interaction'], k)
            for i, tag in enumerate(('plain_', 'memory_')):
                check(table[i][i] == c[tag + k]['branches'][s]['table'], (k, s, i))
    for s in SCENES:
        check(b['live']['branches'][s]['table'] == c['memory_near_64']['branches'][s]['table'], s)
        check(b['old']['branches'][s]['table'] == data['b1']['baseline']['initial'][s], s)
    for panel in (d, spaced):
        for k, arm in panel.items():
            for s in SCENES:
                row = arm[s]
                counts(row['table'], s)
                check(row['actual_min_gap'] >= -0.001, (k, s))
                check(row['columns'] <= 648 * 416 + 189 * 128, (k, s))
                check(row['table'] == panel['near_' + k.rsplit('_', 1)[1]][s]['table'], (k, s))
                if panel is spaced and k.endswith(('_renew', '_prior')):
                    check(row['same_tick'] == 0, (k, s))
    for tag, expected in [('near_one', [(325, 223, 100), (358, 190, 100), (366, 134, 148)]),
                          ('near_prior', [(325, 222, 101), (358, 166, 124), (365, 134, 149)]),
                          ('near_renew', [(325, 222, 101), (358, 166, 124), (426, 134, 88)])]:
        check([counts(spaced[tag][s]['table'], s) for s in SCENES] == expected, tag)
    check(d['near_renew']['outward']['table'] == spaced['near_renew']['outward']['table'], 'timing')


if __name__ == '__main__':
    results = receipts()
    learn(results)
    motion(results)
    print('C22 OK. 10 receipts, 2 preserved failures, 8 summaries and all motion tables checked.')
