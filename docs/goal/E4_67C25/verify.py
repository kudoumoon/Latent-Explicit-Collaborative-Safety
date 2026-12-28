"""Validate the public ledger and internal arithmetic. No private data required."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parents[2]/'experiments'/'E4_67C25_response'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def provenance():
    files = {p.name for p in ROOT.iterdir() if p.is_file() and p.name != 'public.sha256'}
    for line in (ROOT/'public.sha256').read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        files.remove(filename)
        require(sha(ROOT/filename) == digest, filename)
    require(not files, 'unlisted files')
    rows = list(csv.DictReader((ROOT/'runs.csv').read_text().splitlines()))
    commands = list(csv.DictReader((ROOT/'commands.tsv').read_text().splitlines(), delimiter='\t'))
    tasks = [r['task'] for r in rows]
    require(len(tasks) == len(set(tasks)) == 15 and tasks == [v['task'] for v in commands], 'tasks')
    pins = {r['task']: r['receipt'] for r in rows}
    model_count = 0
    for row, cmd in zip(rows, commands):
        tag = row['task']
        require(row['start_utc'] <= row['end_utc'] and row['exit'] == '0'
                and len(row['commit']) == 40, tag)
        if not pins[tag]:
            require(tag.startswith('c25test') and cmd['module'] == 'unittest', tag)
            continue
        receipt = read(tag+'.receipt.json')
        added = receipt.pop('checkpoints', {})
        body = (json.dumps(receipt, sort_keys=True, indent=2)+'\n').encode()
        require(hashlib.sha256(body).hexdigest() == pins[tag], 'receipt '+tag)
        script = 'fit' if cmd['module'] == 'repeat' else cmd['module']
        require(sha(CODE/(script+'.py')) == receipt['script'], 'script '+tag)
        if 'training' in receipt:
            traces = read(tag+'.train.json')
            seed = 2400+int(tag[-1])
            require(set(added) == set(traces) and all(len(v) == 64 for v in added.values()), tag)
            require(len(traces) == (18 if tag == 'c25c1' else 3), tag)
            for entry in traces.values():
                require(entry['epochs'] == len(entry['danger_missDanger_miss']) == 24
                        and entry['seed'] == seed and entry['config']['channels'] == 2048, tag)
            model_count += len(added)
        if 'summary' in receipt:
            require(sha(ROOT/(tag+'.json')) == receipt['summary'], 'summary '+tag)
    require(model_count == 27, 'weights')
    for i, t in enumerate(('c25a1', 'c25rep2', 'c25rep3'), 1):
        r = read(f'c25pairs{i}.receipt.json')['inputs']
        require(r['C25'] == pins[t] and r['predictions'] == read(t+'.receipt.json')['predictions'], t)
    require(read('c25chosen1.receipt.json')['inputs']['C25'] == pins['c25c1'], 'C5 scores')
    require(read('c25c1.receipt.json')['cache'] == pins['c25bank1'], 'C5 inputs')
    require(read('c25ray1.receipt.json')['chosen'] == pins['c25chosen1'], 'C5 rays')
    for task, last in [('c25stop1', 'c25ray1'), ('c25demo1', 'c25stop1')]:
        require(read(task+'.receipt.json')['inputs'] ==
                [pins['c25c1'], pins['c25chosen1'], pins[last]], task)


def budget(row):
    t = row['table']
    require(sum(t.values()) == row['actions'] == 1008 and t['CONTACT_PASS'] == 44
            and t['FREE_PASS'] == 568 and row['unknown'] == row['normal_reject'] == 0
            and t['PENETRATION_PASS'] == row['unsafe_pass'] == 28-row['fixed'], 'C5 budget')


def chosen():
    c = read('c25chosen1.json')
    budget(c['V3'])
    require(c['V3']['unsafe_pass'] == 28 and len(c['policies']) == 42, 'chosen')
    for k, pair in c['policies'].items():
        one, two = pair['1'], pair['2']
        for row in (one, two):
            budget(row)
            require(row['pixels'] == 1024*row['reads'], k)
        require(one['reads'] == 640 and two['reads'] == 1280-one['fixed'], k)
    for k in ('C16_RGB', 'C24_H', 'early', 'late'):
        require(c['policies'][k]['1']['fixed'] == 28, k)
    require(c['policies']['early']['1']['no_alarm_fixed'] == 4, 'silent')
    ray = read('c25ray1.json')['policies']['early_center']
    require(ray['1']['states']['LOCAL_REFUTATION'] == 62
            and ray['refuted_then_proved_elsewhere'] == 2, 'local replies')
    stop = read('c25stop1.json')
    require(sum(map(len, stop.values())) == 44, 'stopping arms')
    for choices in stop.values():
        for r in choices.values():
            budget(r)
            require(r['reads'] == r['second']+640 and r['second']+r['stopped'] == r['pool']
                    and r['recovered']+r['lost'] == r['eligible_gain'], 'stop')
    replay = read('c25demo1.json')
    ranks = read('ranks.json')
    require(len(replay['tables']) == 8 and sum(x['reads'] for x in replay['tables'].values())
            == 6925, 'demo')
    for arm, audit in ranks.items():
        both, prior, updated, neither = audit['both_initialOnly_updatedOnly_neither']
        require(both+prior+updated+neither == audit['n'], arm)
        for key, number in [('initial', both+prior), ('proof', both+updated)]:
            entry = replay['tables'][arm+'__'+key]
            budget(entry)
            require(entry['second'] == number and not entry['unsafe_pass'], arm)
        require(both+updated == audit['paid'] == stop[arm]['proof']['second'], arm)
        for v in audit['stats'].values():
            require(v['recovered'] == sum(x <= audit['paid'] for x in v['ranks']) ==
                    len(audit['opportunities']), arm)
    examples = {(d['history'], d['side'], d['length']): d for d in replay['examples']}
    a, b, c = [examples[k] for k in [(49, 1, .6), (55, 1, .6), (55, 0, .6)]]
    require(a['movement'] == b['movement'] and b['risk'] < c['risk']
            and b['reads'][1]['points'] == 224 and b['reads'][1]['tile'] == 86
            and b['final'] == 'REJECT' and a['final'] == c['final'] == 'PASS', 'contrast')


def dynamic():
    changes = read('withdrawals.json')
    rows = changes['rows']
    require(changes['private'] == read('c25pairs1.receipt.json')['private']
            and len(rows) == 40 and sum(x['label'] == 'BLOCK' for x in rows) == 11
            and all(x['after'] < .5 <= x['before'] and not x['offline_hits'][0] for x in rows)
            and sum(any(x['offline_hits']) for x in rows) == 2, 'withdrawals')
    for i in range(1, 4):
        data = read(f'c25pairs{i}.json')
        require(data['physical_review'] is None and data['v3']['revised_decisions'] is None,
                'offline only')
        for key, count in [('within', 856), ('across', 180), ('main', 415), ('reverse', 13)]:
            require(data['pairs'][key]['n'] == count, key)
        require(data['pairs']['within']['ceiling'] == 369, 'paired evidence')
        roster = data['candidates']
        for arm in roster.values():
            require(arm['selected'] == 352 and arm['requests'] == 1408, 'queue')
        require(roster['C24']['sources']['C24']['hit'] == 23
                and roster['G']['sources']['C24']['hit'] == 26
                and roster['early']['sources']['early']['hit'] == [21, 21, 22][i-1], 'retrieval')
        require(data['after_miss']['binary']['n'] + roster['early']['first'] == 2947,
                'binary denominator')


if __name__ == '__main__':
    provenance()
    chosen()
    dynamic()
    print('C25 public audit OK | 15 jobs | 27 checkpoints | 1008 requests x 8 | 3 CF seeds')
