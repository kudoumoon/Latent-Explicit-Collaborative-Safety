"""Recount published T2 development records. No model weights or data required."""
from pathlib import Path
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent / 'results/c53'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def audit():
    jobs = load('jobs')
    for path, digest in jobs['sha256'].items():
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
    for job in jobs['runs']:
        check(job['exit'] == 0, job['run'])
    rows, stats, trace = load('records'), load('summary'), load('trace')
    check([r['i'] for r in rows] == list(range(40)), 'rows')
    ids = [i for i, r in enumerate(rows) if r['outputs'] is not None]
    check(ids == list(range(20, 28)) + list(range(32, 40)) == load('release')
          == [r['i'] for r in trace], 'coverage')
    check(sum(r['truth'] == 'BLOCK' for r in rows) == 20, 'truth')
    def read(i, arm='hy'):
        return rows[i]['outputs'][arm]
    for arm, report in stats['risks'].items():
        for i in ids:
            a = read(i, arm)
            check(math.isclose(a['probability'], sum(a['seed_scores']) / 3, abs_tol=1e-12)
                  and a['alert'] == (a['probability'] >= .5), 'score')
            sites = set([a['hard_site'], *a['seed_sites'], *a['soft_sites']]) - {None}
            check(set(map(int, a['history'])) == sites, 'addresses')
            for center in sites:
                past = a['history'][str(center)]
                check([p['frame'] for p in past] == [24, 36, 42], 'time')
                for p in past:
                    cell = p['cell']
                    check(0 <= cell < 1560 and 0 < p['weight'] <= 1 and
                          max(abs(cell//52-center//52), abs(cell%52-center%52)) <= 7, 'match')
        for label, good, bad in [('BLOCK', 'tp', 'fn'), ('FREE', 'tn', 'fp')]:
            cohort = [i for i in ids if rows[i]['truth'] == label]
            correct = sum(read(i, arm)['alert'] == (label == 'BLOCK') for i in cohort)
            check(len(cohort) == report[good]+report[bad] == 8 and correct == report[good], 'counts')
        for axis, step in [('action', 1), ('history', 2)]:
            pairs = [(i, i+step) for i in ids if not i & step]
            right = sum((read(i, arm)['probability']-read(j, arm)['probability']) *
                        (1 if rows[i]['truth']=='BLOCK' else -1) > 0 for i, j in pairs)
            check(len(pairs) == 8 and report[axis+'_right'] == right, axis)
    for name, counts in stats['hy_deletion'].items():
        check(counts['changed'] == [i for i in ids if
              abs(read(i)['checks'][name]-read(i)['probability']) > 1e-6], name)
        check(counts['flipped'] == [i for i in ids if
              (read(i)['checks'][name] >= .5) != read(i)['alert']], name)
    check([i for i in ids if read(i)['probability'] != read(i, 'hy_roll')['probability']] == [22],
          'fixed-model shift')
    check(all(read(i)['soft_sites'] != read(i, 'hy_roll')['soft_sites'] for i in ids), 'rank shift')
    for row in trace:
        r = rows[row['i']]
        check(r['truth'] == row['truth'], 'join')
        for name, item in row['detail'].items():
            check(item['paid'] == 17*360*64, 'budget')
            if name in ('GG', 'HH', 'HG', 'GH'):
                check(item['positive_extra'] == 17*32, 'fill')
            plan = {'GG':'multi_geometry', 'HH':'multi_hy'}.get(name, name)
            if plan in r['plans']:
                check(item['timely'] == r['plans'][plan]['timely'], 'timely')
    for name in trace[0]['detail']:
        cases = [(r['i'], r['detail'][name]) for r in trace]
        block = [(i, a) for i, a in cases if rows[i]['truth']=='BLOCK']
        hit = [i for i, a in block if a['timely']]
        on_time = [i for i, a in block if a['physical_timely']]
        false = [i for i, a in cases if rows[i]['truth']=='FREE' and a['physical_tick'] is not None]
        print(name, 'target', hit, 'physical', on_time, 'false', false)


if __name__ == '__main__':
    audit()
