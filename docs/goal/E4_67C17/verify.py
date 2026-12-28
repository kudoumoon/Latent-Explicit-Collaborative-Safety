"""Verify published C17 summaries, not the original confidential tensors."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = dict(A='intent', B1='natural', B2='natural', C='transfer', D='stale',
            E1='focus', E2='focus', F='replay', G='support', H='acceptance', H2='pending')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def public():
    files = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ')
        check(name not in files and digest(name) == pin, name)
        files.add(name)
    expected = {k+'/'+n for k in PLAN for n in ('runs.csv', 'summary.json')}
    check(files == expected | {'commands.tsv'}, 'file coverage')
    data, tasks = {}, {}
    for k, plan in PLAN.items():
        data[k] = json.loads((ROOT/k/'summary.json').read_text())
        with (ROOT/k/'runs.csv').open() as f:
            row, = csv.DictReader(f)
        check(row['task'] not in tasks and row['exit'] == '0' and row['device'] == 'cpu'
              and row['start_utc'] <= row['end_utc'] and row['evidence'] == 'done.json'
              and row['protocol_sha256'] == digest(plan+'.md')
              and len(bytes.fromhex(row['commit'])) == 20 and all(
                  len(bytes.fromhex(v)) == 32 for name, v in row.items() if name.endswith('_sha256')), k)
        tasks[row['task']] = row
    with (ROOT/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    check(len(commands) == len(tasks) and set(tasks) == {v['job'] for v in commands}, 'commands')
    for cmd in commands:
        args = cmd['arguments'].split()
        for j, arg in enumerate(args):
            if arg.startswith('C17/'):
                p = tasks['ci28'+arg[4:]]
                check(p['end_utc'] <= tasks[cmd['job']]['start_utc'], 'parent order')
                if j+1 < len(args) and len(args[j+1]) == 64:
                    check(args[j+1] == p['evidence_sha256'], 'parent hash')
    return data


def validate(z):
    for k in ('B2', 'E2'):
        s = z[k]
        check(s['population']['scopes']['BLOCK'] == 228 and
              s['population']['scopes']['unknown'] == 86 and
              s['population']['scopes']['slate'] == 91, 'dynamic scope')
        for model in s['risk'].values():
            check(model['unknown_alarm']+model['unknown_miss'] == 86, 'alerts')
        for method in s['location']['4'].values():
            check(0 <= method['BLOCK']['hits'] <= 91, 'retrieval ceiling')
    for k in ('H', 'geo', 'shift'):
        q = z['E2']['budget'][k]
        check(q['selected'] == sum(q['selected_by_label'].values()) == 352 and
              q['sources'][k]['hit'] == 23, 'dynamic budget')
    check(z['E2']['budget']['H']['sources']['H']['without_alarm'] == 19, 'retrieval independence')
    for k, base, requests, fixed, normal in [('A', 28, 86, 26, 612), ('C', 32, 80, 32, 348)]:
        original = z['F']['policy'][k]['original']
        check(original['queries'] == requests and original['fixed'] == fixed, 'control')
        for row in (*z['F']['policy'][k].values(), *z['G'][k].values()):
            check(row['fixed']+row['unsafe_pass'] == base and row['normal_pass'] == normal
                  and row['queries'] == requests+row['added'], 'audit counts')
        check(z['G'][k]['H']['fixed'] == fixed, 'maintenance')
    check(z['D']['no_refresh']['unsafe_pass'] == 20 and
          z['D']['if_refreshed']['H']['fixed'] == 20 and
          z['D']['trust_old']['normal_reject'] == 48, 'unseen outcome')
    for k in ('A', 'C', 'D', 'E'):
        check(all(z['H2'][k][f] == v for f, v in z['H'][k].items()), 'interface stability')
    check(sum(x['actions'] for x in z['H'].values()) == 4716 and
          z['H2']['D']['pending_new'] == 5 and z['H2']['D']['maintenance_checked'] == 108
          and z['H2']['E']['addresses'] == 12240, 'command coverage')


if __name__ == '__main__':
    validate(public())
    print('C17 public checks passed. 11 jobs, 4716 single-candidate interface checks.')
