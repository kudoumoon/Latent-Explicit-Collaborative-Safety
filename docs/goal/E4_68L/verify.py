"""Public artifact checks. Python 3.10+, no model, weights or dataset required."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'


def read(name):
    return json.loads((RESULTS/(name+'.json')).read_bytes())


def require(valid, label):
    if not valid:
        raise ValueError(label)


def verify():
    runs = read('runs')
    require(len(runs) == 12 and {k for k, v in runs.items() if v['exit']} == {'l68dual1'},
            'execution inventory')
    for name, run in runs.items():
        require(run['branch'] == 'research/e4-v2' and run['start'] <= run['end'], name)
        if 'done.json' in run['hashes']:
            require(sha256((RESULTS/(name+'.json')).read_bytes()).hexdigest()
                    == run['hashes']['done.json'], 'receipt '+name)
    require(runs['l68test2']['tests'][0] == 41 and runs['l68test2']['tests'][1] >= 2408, 'tests')
    learn = read('l68nest1')
    seen = set()
    for split in learn['splits']:
        a, b = split['exclude']
        require(split['train'] == [i for i in range(39) if i//3 % 4 not in (a, b)], 'leakage')
        seen.add(tuple(sorted([a, b])))
    require(len(seen) == 6, 'inner folds')
    trace = read('l68trace1')
    joint = trace['results']['joint']['matched_vs_clear']['selective']['warning_both']
    require(trace['rows'] == 1074 and joint['n'] == 61 and
            [joint[k][-1] for k in ('positive', 'negative', 'tie')] == [2, 1, 58], 'L1')
    gate, table = read('l68gate1'), read('l68eval1')
    require(len(gate['counts']) == 12 and table['pred'] == gate['pred'] and
            len(table['scores']) == 46 and table['feedback']['remove']['drop']['n'] == 0, 'L2')
    prior = table['scores']['I8']
    for name, row in table['scores'].items():
        require(row['missed'] == prior['missed']-row['recovered']+row['lost']
                and row['false_free'] == prior['false_free']+row['added_free']-row['cleared_free'], name)
    data, dual = read('l68data1'), read('l68dual2')
    p = data['p0']
    require(sum(k[1] for k in p['counts'].values())-p['overlap_a_f3'] == p['unique'] == 1578
            and data['p1']['core_cells_checked'] == 168 and data['p2']['first_frames_verified'] == 50,
            'Batch01')
    require(data['alignment']['dual'] == runs['l68dual2']['hashes']['done.json'], 'join')
    for tag, s in dual['layers'].items():
        require(s['quads'] == data['alignment']['slices'][tag]['n'], tag)
    transfer = read('l68trans1')
    require(transfer['fits'] == 84 and len(transfer['results']) == 10, 'L3 fits')
    for name, rows in transfer['results'].items():
        for tag, row in rows.items():
            base = transfer['results']['K5'][tag]
            require(sum(r['miss'] for r in row['mothers']) ==
                    sum(r['miss'] for r in row['by_source'].values()) == row['miss'] ==
                    base['miss']+row['vs_k5']['harmful']-row['vs_k5']['corrected'], name)
    rail, check = read('l68rail1'), read('l68recheck1')
    require(rail['all']['authorized'] == 0 and check['pin'] == runs['l68rail1']['hashes']['done.json'],
            'two-rail input')
    for sub in ('all', 'visible', 'missing', 'occluded'):
        for name in ('both', 'first'):
            v = check[sub][name]
            require(v['scoped']['miss'] == 0 and v['scoped']['false'] == v['min_errors'], sub)
    print('E4.68-L public receipts and aggregate invariants verified')


if __name__ == '__main__':
    verify()
