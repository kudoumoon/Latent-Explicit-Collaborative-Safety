"""Public byte, fold, risk and paid-decision checks. Standard library only."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parent


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def sha(path, csv_source=False):
    data = path.read_bytes()
    if csv_source:
        data = data.replace(b'\n', b'\r\n')
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def rows(name):
    with (ROOT/name).open(newline='') as f:
        yield from csv.DictReader(f)


def provenance():
    for line in (ROOT/'public.sha256').read_text().splitlines():
        h, path = line.split('  ', 1)
        need(sha(ROOT.parents[2]/path) == h, path)
    roster = list(rows('runs.csv'))
    need(len({r['run'] for r in roster}) == len(roster) == 41, 'run directories')
    need({r['task']:r['exit'] for r in roster if r['exit'] != '0'} ==
         {'a68capture1':'1', 'a68capture2':'2'}, 'failure ledger')
    pins = {r['task']: r['receipt'] for r in roster}
    fits = set()
    for name, pin in pins.items():
        if not pin:
            need(name.startswith('a68test') or name in ('a68capture1', 'a68capture2'), name)
            continue
        receipt = name+'.receipt.json'
        need(sha(ROOT/receipt) == pin, name)
        m = read(receipt)
        for key, h in m.get('models', {}).items():
            run = read(next(k for k, v in pins.items() if v == h)+'.receipt.json')
            need(run['mode']+str(run['seed']) == key, key)
        if 'fits' in m:
            ident = m['mode'], m['seed']
            need(ident not in fits and m['capture'] == pins['a68capture3'], name)
            fits.add(ident)
            path = name+'.train.json'
            need(sha(ROOT/path) == m['fits'], path)
            folds = read(path)
            need(len(folds) == 6 and m['epochs'] == 24, path)
            for k, f in folds.items():
                start = int(k)*28
                need(f['held'] == list(range(start, start+28)) and
                     len(f['weights']) == 64 and len(f['losses']) == 24 and
                     all(math.isfinite(x) for x in f['losses']), path)
        for file, h in m.get('files', {}).items():
            if file.startswith('replay_'):
                continue  # Private sensor ledger and arrays
            public = name+'.json' if file == 'summary.json' else name+'.'+file
            need(sha(ROOT/public, file.endswith('.csv')) == h, public)
    need(len(fits) == 30 and read('a68capture3.receipt.json')['verified'] == 168, 'training')


def grouped(name, key='model'):
    seen = defaultdict(list)
    for r in rows(name):
        seen[r[key]].append(r)
    return seen


def verify_scores(task):
    report = read(task+'.json')
    gates = report['decisions']['gates']
    qualities = report['contrast']['models']
    for name, group in grouped(task+'.contrast_actions.csv').items():
        ref = qualities[name]['quality']['prior']
        need(Counter(r['truth'] for r in group) == {'PENETRATION':396, 'FREE':568, 'CONTACT':44},
             name)
        err = sum((float(r['prior_risk'])-(r['truth']=='PENETRATION'))**2 for r in group)
        miss = sum(float(r['prior_risk']) < .5 and r['truth']=='PENETRATION' for r in group)
        hit = sum(float(r['prior_points']) > 0 for r in group)
        need(miss == ref['miss'] and hit == ref['first_hit'] and
             abs(err/1008-ref['brier']) < 1e-12, name)
    for name, group in grouped(task+'.contrast_pairs.csv').items():
        for kind, n in [('side',132), ('event',96)]:
            z = [r for r in group if r['kind'] == kind]
            m = qualities[name][kind]['prior']
            need(len(z) == n and m['win'] == sum(float(r['prior_delta']) > 0 for r in z)
                 and m['joint'] == sum(float(r['prior_delta']) > 0 and int(r['prior_hit'])
                                       for r in z), name)
    for name, group in grouped(task+'.decisions.csv').items():
        need(len({(r['history'],r['side'],r['prefix']) for r in group}) == len(group) == 1008, name)
        for stage, fields, final in [('self', ['self'], 'self_final'),
                                     ('post', ['center','second'], 'center_final')]:
            expected = gates[stage][name]['union']
            count = fixed = 0
            for r in group:
                hit = any(int(r[f+'_count'] or 0) > 0 for f in fields)
                issued = [r['center' if f=='center' else f+'_tile'] != '' for f in fields]
                count += sum(issued)
                allowed = r['before'] == 'PASS'
                need(r[final] == ('REJECT' if hit else r['before']), 'authority')
                need(r['truth']=='PENETRATION' or r[final]=='PASS', 'normal action')
                if stage == 'self':
                    need(issued[0] == (allowed and max(float(r['alarm']),float(r['q'])) >= .5),
                         'dual entry')
                else:
                    need(issued[0] == allowed, 'first purchase')
                    need(issued[1] == (allowed and int(r['center_count']) == 0 and
                         max(float(r['updated']),float(r['updated_q'])) >= .5), 'second purchase')
                fixed += hit and allowed
            need((count, fixed, 28-fixed) == (expected['total'], expected['fixed'],
                                             expected['unsafe_pass']), name)
    return gates


def main():
    provenance()
    for n in (1, 2, 3):
        verify_scores('a68score'+str(n))
    seen = set()
    cost = Counter()
    for line in (ROOT/'a68demo1.requests.jsonl').read_text().splitlines():
        r = json.loads(line)
        seen.add((r['history'], r['side'], r['prefix'], r['center']))
        cost[r['center']] += len(r['reads'])
        hit = any(x['count'][-1] > 0 for x in r['reads'])
        need(r['final'] == ('REJECT' if hit else r['initial']), 'demo')
    need(len(seen) == 2016 and cost == {False:81, True:696}, 'single-request totals')
    counter = Counter()
    for r in rows('a68demo1.interventions.csv'):
        delta = (float(r['after']) >= 0)-(float(r['before']) >= 0)
        need(delta*(1 if r['direction']=='add' else -1) == int(r['crossing']), 'sign')
        if r['arm']=='H' and int(r['crossing'])==1:
            counter[r['event'], r['pair']] += 1
    need(Counter(event for (event,_), n in counter.items() if n==2) ==
         {'remove':53, 'move':2}, 'intervention')
    print('OK: 41 jobs, 180 folds, 3 scored panels, 2016 service replays, signed exchanges')


if __name__ == '__main__':
    main()
