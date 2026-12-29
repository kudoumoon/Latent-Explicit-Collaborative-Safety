"""Verify anonymous group sums, paired comparisons and frozen archives."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root/name).read_bytes())


def equal(a, b):
    if not isclose(a, b, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError((a, b))


def verify(rows, index, report, reference=None):
    values = [(v[index] if reference is None else v[index]-v[reference]) for n, v in rows]
    averages = [val/n for (n, v), val in zip(rows, values)]
    equal(sum(n for n, _ in rows), report['n'])
    equal(len(rows), report['groups'])
    equal(sum(values), report['total'])
    equal(mean(averages), report['macro'])
    if len(rows) > 1:
        subs = [mean(averages[:i]+averages[i+1:]) for i in range(len(rows))]
        equal(min(subs), report['leave'][0])
        equal(max(subs), report['leave'][1])


def recount():
    with (root/'runs.csv').open() as f:
        runs = {r['task']: r for r in csv.DictReader(f)}
    for name, tag in [('summary', 'score1'), ('cg', 'cgscore1'),
                      ('feedback', 'fbscore1'), ('edges', 'edges1')]:
        actual = hashlib.sha256((root/(name+'.json')).read_bytes()).hexdigest()
        run = runs['s67c7f'+tag]
        if actual != run['evidence_sha256'] or run['exit'] != '0':
            raise ValueError(name)
    count = 0
    for file, data in load('groups.json').items():
        stats = load(file)['stats']
        if data['rows'].keys() != stats.keys():
            raise ValueError(file)
        for k, rows in data['rows'].items():
            names = data['methods'][k]
            if set(names) != stats[k].keys():
                raise ValueError(k)
            for i, name in enumerate(names):
                item = stats[k][name]
                verify(rows, i, item)
                verify(rows, 0, item['diff'], i)
                if 'fine_minus_coarse' in item:
                    verify(rows, i, item['fine_minus_coarse'], names.index(name+'_8'))
                count += 1
    print('verified method-metric pairs', count)


if __name__ == '__main__':
    recount()
