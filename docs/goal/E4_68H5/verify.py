"""Offline release verification. No access to private training data required."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E4_68H5_update import recount


def check(test, name):
    if not test:
        raise ValueError(name)


def read(name):
    return json.loads((HERE/'results'/(name+'.json')).read_bytes())


def verify():
    for line in (HERE/'public.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        check(sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    index = read('runs')
    for name, entry in index.items():
        check(entry['exit'] == 0 and entry['start'] <= entry['end'], name)
        if 'done.json' in entry['hashes']:
            check(sha256((HERE/'results'/(name+'.json')).read_bytes()).hexdigest()
                  == entry['hashes']['done.json'], name)
    observe, fit, judge, review, guard = [read('h68'+name+'1')
                                        for name in ('sample', 'update', 'judge', 'check', 'guard')]
    check(156 == observe['calls'] and observe['cost'] == 156*429 == observe['valid'], 'fee')
    check(fit['observations'] == index['h68sample1']['hashes']['done.json']
          and judge['trained'] == index['h68update1']['hashes']['done.json']
          and fit['predictions'] == guard['predictions']
          and review['actions'] == guard['actions'] == judge['actions'] == recount.ACTIONS,
          'chain')
    traces = read('optimization')
    check(len(traces) == fit['models'] == 16, 'fit count')
    for row in traces:
        fold = row['fold']
        check(row['test'] == list(range(fold, 13, 4)) and
              sorted(row['train']+row['test']) == list(range(13))
              and row['trace'][-1][1] < 1e-8, 'training')
    metrics = judge['metrics']
    for name, row in metrics.items():
        t = row['triples']
        check(t['vary'] == 45 and t['stable'] == 397 and
              isclose(t['brier_level']+t['brier_within'], row['brier'], abs_tol=1e-12), name)
        check(sum(row['by_kind'])+row['missed'] == 345 and
              row['false_free']+row['false_contact'] == 81+row['new_false']-row['cleared_false']
              and row['missed'] == 166-row['recovered']+row['new_miss'], name)
    for name, effect in judge['effects'].items():
        for field in ('recovered', 'new_miss', 'new_false', 'cleared_false', 'n'):
            n = effect['total'][field]
            check(n == sum(s[field] for s in effect['parents']) ==
                  sum(s[field] for s in effect['folds']) ==
                  effect['stable'][field] + effect['varying'][field], (name, field))
    check(all(v['brier_change'] > 0 for part in ('folds', 'leave_one')
              for v in judge['effects']['before'][part]), 'Brier direction')
    check(review['static'] == recount.static() and review['dynamic'] == recount.dynamic(),
          'public decision ledgers')
    hist = review['warnings']['danger_histogram']
    for name in {v[0] for v in hist}:
        check(sum(v[5] for v in hist if v[0] == name) == 345 and
              sum(v[5] for v in hist if v[0] == name and not v[4]) == metrics[name]['missed'],
              name)
    disputes = guard['disagreements']
    check(len(disputes) == 23 and all(d['old'] >= .5 > d['free'] for d in disputes), 'dispute')
    n = sum(d['danger'] and d['center'] for d in disputes)
    m = sum(not d['danger'] and d['center'] for d in disputes)
    protected = guard['totals']['protected']
    check((n, m) == (7, 11) and protected['missed'] == 166-n and
          protected['false_free'] == 74+m, 'old-warning protection')
    for name, values in guard['parents'].items():
        for field, total in guard['totals'][name].items():
            check(sum(v[field] for v in values) == total, (name, field))
    for row in guard['totals'].values():
        check(row['alerts'] == 345-row['missed']+row['false_free']+row['false_contact']
              and row['missed'] == 175-row['recovered']+row['new_miss'], 'alert identity')
    check(judge['paired']['decision'] is None and judge['paired']['execution'] is None
          and review['execution'] is None, 'unauthorized extrapolation')
    print('Verified H5 development aggregates, 16 fits, 36 C5 models and three D4 branches.')
    print('No private labels re-generated. No executed action or release approval.')


if __name__ == '__main__':
    verify()
