"""Check exported C24 aggregates with the Python standard library."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def require(ok, name):
    if not ok:
        raise ValueError(name)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read():
    files = {path.name for path in ROOT.iterdir() if path.is_file() and path.name != 'public.sha256'}
    for line in (ROOT/'public.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        files.remove(name)
        require(sha(ROOT/name) == digest, name)
    require(not files, 'incomplete manifest')
    rows = list(csv.DictReader((ROOT/'runs.csv').read_text().splitlines()))
    tasks = [row['task'] for row in rows]
    require(len(tasks) == len(set(tasks)) and tasks ==
            [row.split('\t')[0] for row in (ROOT/'commands.tsv').read_text().splitlines()[1:]],
            'run ledger')
    data = {}
    for row in rows:
        t = row['task']
        require(row['start_utc'] <= row['end_utc'] and len(row['commit']) == 40, t)
        require(row['exit'] == ('1' if t == 'c24test1' else '0'), t)
        if not row['receipt']:
            require(t.startswith('c24test'), 'receipt')
            continue
        rec = json.loads((ROOT/(t+'.receipt.json')).read_text())
        rec.pop('checkpoints', None)
        require(hashlib.sha256((json.dumps(rec, sort_keys=True, indent=2)+'\n').encode()).hexdigest()
                == row['receipt'], 'run provenance '+t)
        if 'summary' in rec:
            f = ROOT/(t+'.json')
            require(sha(f) == rec['summary'], 'summary')
            data[t] = json.loads(f.read_text())
    return (data['c24'+i+'1'] for i in 'abcde')


def main():
    a, b, c, d, e = read()
    for panel, total, hit in [('within', 856, 235), ('across', 180, 64), ('reverse', 13, 0)]:
        q = a['joint'][panel]
        require(q['n'] == total and q['H']['joint'] == hit, panel)
    for row in a['coverage']['queues'].values():
        require(row['selected'] == 352 and row['requests'] == 1408, 'CF cost')
    require(a['unwitnessed']['cases'] == 137 and a['location']['H']['all'] == 72, 'CF slate')
    require(b['panel'] == e['panel'], 'same V11 addresses and budget counts')
    for arm in (b, e):
        require(arm['panel']['movements'] == 759 and arm['panel']['witnessed'] == 105, 'V11 roster')
        for key, r in arm['single'].items():
            require(r['queue_hits'] == arm['cross'][key][key] and
                    r['queued_block']+r['queued_free']+r['queued_contact'] == 92 and
                    sum(r['first_hit_by_read']) == r['four_hits'] <= 105, 'V11 accounting')
    require(all(q['reads'] == 92 and 0 <= q['silent'] <= q['hits'] <= q['queued_block'] <= 92
                for q in e['evidence_queue'].values()), 'E cost')
    bc = json.loads((ROOT/'compared.json').read_text())
    cross = bc['cross']
    require(cross['B']['B'] == b['single']['H']['queue_hits'] == 17 and
            cross['E']['E'] == e['single']['H']['queue_hits'] == 29 and
            cross['mass']['E'] == e['evidence_queue']['H']['hits'] == 33 and
            cross['C4']['C4'] == e['single']['C4']['queue_hits'] == 39, 'paired attribution')
    for pair, values in bc['contrasts'].items():
        left, right = pair.split('_vs_')
        require(cross[left]['E' if left == 'mass' else left] - cross[right][right]
                == values['gain']-values['loss'], 'paired net')
    for name, policy in c['policies'].items():
        for step, row in policy.items():
            require(row['reads'] == 168*int(step) and row['fixed']+row['unsafe_pass'] == 28
                    and sum(row['table'].values()) == 1008 and sum(row['family']) == row['fixed'],
                    'C5 '+name)
    require(c['policies']['H']['1']['fixed'] == 28 and c['references']['H']['fixed'] == 25,
            'benchmarks')
    require(d['schedules']['first']['hit'] == 24 and d['schedules']['value']['hit'] == 23
            and all(x['bought'] == 1408 for x in d['schedules'].values()), 'queue')
    print('C24 public counts and hashes match. Private rows and weights require the server.')


if __name__ == '__main__':
    main()
