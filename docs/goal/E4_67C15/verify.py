"""Cross-check published aggregates and receipts without accessing the private dataset."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLANS = dict(A='extent', B1='memory', B2='memory', C='tokens tokens binding binding binding binding',
             D='role role', E='donor', F='swaps swaps', G='budget budget budget',
             H='competition competition', I='arrival arrival')
FAILED = {'cv27'+name for name in ('tokens1', 'bind1', 'read2', 'swap1', 'query1',
                                    'pool1', 'arrival1')}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    files = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ')
        check(name not in files and sha(ROOT/name) == pin, name)
        files.add(name)
    check(files == {'commands.tsv'} | {k+'/'+v for k in PLANS
                                       for v in ('summary.json', 'runs.csv')}, 'file set')
    data, jobs = {}, {}
    for stage, plans in PLANS.items():
        data[stage] = json.loads((ROOT/stage/'summary.json').read_bytes())
        with (ROOT/stage/'runs.csv').open() as f:
            for plan, row in zip(plans.split(), csv.DictReader(f), strict=True):
                task = row['task']
                check(task not in jobs and row['device'] == 'cpu' and
                      row['start_utc'] <= row['end_utc'], task)
                check(row['exit'] == str(int(task in FAILED)) and
                      row['evidence'] == ('log' if task in FAILED else 'done.json'), task)
                jobs[task] = row
                for name, value in row.items():
                    if not name.endswith('_sha256'):
                        continue
                    if task == 'cv27pool1' and name in ('manifest_sha256', 'packages_sha256',
                                                        'protocol_sha256'):
                        check(not value, 'preflight receipt')
                    else:
                        check(len(bytes.fromhex(value)) == 32, name)
                if task != 'cv27pool1':
                    check(row['protocol_sha256'] == sha(ROOT/(plan+'.md')), task+' protocol')
    with (ROOT/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    check({r['job'] for r in commands} == set(jobs) and len(jobs) == len(commands) == 21
          and FAILED <= set(jobs), 'jobs')
    for item in commands:
        fields = item['arguments'].split()
        for i, field in enumerate(fields):
            if field.startswith('C15/'):
                job = jobs['cv27'+field[4:]]
                check(job['exit'] == '0' and fields[i+1] == job['evidence_sha256'],
                      item['job']+' parent')
    return data


def verify(q):
    a = q['A']['dev']
    for window, expected in zip(('old', 'current', 'joint'), (130, 107, 147)):
        w = a['windows'][window]['same_role']
        check(w['proof']['scope']['n'] == expected and
              sum(w[x]['scope']['n'] for x in ('no_proxy', 'partial', 'proof')) == 163, 'A')
    check(len(q['B1']['methods']) == 70, 'B1')
    b = q['B2']
    for scope, rows in b['coverage'].items():
        for name, m in rows.items():
            check(m['n'] == b['population'][scope] and m['hits'] <= rows['grid']['hits'], 'B2')
    for name, n in q['E']['self_BLOCK'].items():
        check(b['coverage']['BLOCK'][name]['hits'] == n, 'E')
    for t in ('1051', '2027'):
        p = q['E']['all']['unalerted_H']['methods']
        for k in ('own_minus_peer', 'peer_minus_cross'):
            v = p['index_H_'+t][k]['macro']-p['index_geo'][k]['macro']
            check(abs(v-p['index_H_'+t+'_minus_geo'][k]['macro']) < 1.e-12, 'E contrast')
    check(len(q['C']['risk']) == 44, 'C')
    for name, v in q['C']['risk'].items():
        for k, n in [('within', 856), ('across', 180)]:
            check(sum(v[k][m] for m in ('ordered', 'tie', 'wrong')) == n, name)
        check(sum(v['main'][m] for m in ('primary', 'tie', 'loss')) == 415, name)
    for method, panels in q['H'].items():
        for scope, row in panels.items():
            if scope != 'strict_missing':
                for a1, b1 in [('oracle_mean', 'restricted_mean'), ('all_max', 'all_max')]:
                    check(q['D']['order'][a1][scope][method]['hits'] == row[b1]['wins'], 'D')
            for k in row:
                if '_to_' in k:
                    x, y = k.split('_to_')
                    check(row[y]['wins']-row[x]['wins'] == row[k]['gain']-row[k]['loss'],
                          'H edge')
    for name, variants in q['F']['effects'].items():
        for v in variants.values():
            u = v['specific']
            check(u['n'] == v['danger_shared']['n'] == v['free']['n'], 'F count')
            if u['n']:
                check(abs(u['excess']['macro']-u['content']['macro']-u['mismatch']['macro'])
                      < 1.e-12, name)
    g = q['G']['results']
    check(len(g) == 35, 'G plans')
    for v in g.values():
        check(v['moving']['lookups'] == 11880 and v['moving']['gated_lookups'] == 456, 'G')
        for row in v.values():
            check(row['hits'] == row['suppressed']+row['gated_hits'], 'G gate')
    for name in ('H', 'X', 'shift', 'shuffle', 'Z', 'rgb'):
        check(g['part_'+name]['BLOCK']['hits'] ==
              q['C']['location']['4'][name]['BLOCK']['hits'], 'C/G')
    i = q['I']
    cells = [i[f'missing_{n:03b}']['n'] for n in range(8)]
    check(cells == [16, 7, 6, 27, 9, 6, 9, 6] and sum(cells) == 86, 'I')
    for name, alerts in i['block']['alerts'].items():
        check(alerts == q['C']['risk'][name]['absolute']['alarms']['dynamic'], 'I alerts')
    for name, rates in i['absent']['queries'].items():
        check(rates['hits'] == g[name]['absent']['hits'], 'I coverage')
    print('C15 public evidence OK. 21 jobs, 14 successes, 7 failures.')


if __name__ == '__main__':
    verify(load())
