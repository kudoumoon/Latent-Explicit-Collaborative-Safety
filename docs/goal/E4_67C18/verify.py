"""Validate public C18 records and identities. No private tensor replay."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = dict(A='segment', B='stale', C='ray', D1='dynamic', D2='dynamic',
            E1='panel', E2='ray', E3='ray', F='timed', G='clearance', H='renewal')


def check(ok, name):
    if not ok:
        raise ValueError(name)


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def public():
    files = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ')
        check(name not in files and digest(name) == pin, name)
        files.add(name)
    expected = {k+'/runs.csv' for k in PLAN} | {k+'/summary.json' for k in PLAN if k != 'E1'}
    check(files == expected | {'commands.tsv'}, 'file coverage')
    data, tasks = {}, {}
    for key, plan in PLAN.items():
        if key != 'E1':
            data[key] = json.loads((ROOT/key/'summary.json').read_text())
        with (ROOT/key/'runs.csv').open() as f:
            row, = csv.DictReader(f)
        check(row['task'] not in tasks and row['exit'] == '0'
              and row['device'] == ('gpu1' if key == 'E2' else 'cpu')
              and row['start_utc'] <= row['end_utc'] and row['evidence'] == 'done.json'
              and row['protocol_sha256'] == digest(plan+'.md')
              and len(bytes.fromhex(row['commit'])) == 20 and all(
                  len(bytes.fromhex(v)) == 32 for k, v in row.items() if k.endswith('_sha256')), key)
        tasks[row['task']] = row
    with (ROOT/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    check(len(commands) == len(tasks) and set(tasks) == {v['job'] for v in commands}, 'commands')
    for cmd in commands:
        args = cmd['arguments'].split()
        for j, arg in enumerate(args):
            if not arg.startswith('C18/'):
                continue
            p = tasks['cq28'+arg[4:]]
            check(p['end_utc'] <= tasks[cmd['job']]['start_utc'], 'parent order')
            if j+1 < len(args) and len(args[j+1]) == 64:
                if cmd['job'] == 'cq28e2':
                    check(args[j+1] == 'a8b8befdc7b18a5a7737dd5f14714ad381dbc697bf2a1df39019ec0e5747f494',
                          'E1 numeric index')
                else:
                    check(args[j+1] == p['evidence_sha256'], 'receipt')
    return data


def validate(z):
    check(z['A']['A']['policy']['H']['added'] == 8 and
          z['C']['A']['policy']['H']['added'] == 218, 'coarse triggers')
    check(z['D1']['dev'] == 90 and z['D2']['budget']['H']['sources']['H']['hit'] == 23,
          'development')
    check(z['E2']['histories'] == 108 and z['E2']['shape'] == [4, 30, 52, 2048]
          and z['E2']['dtype'] == 'torch.bfloat16', 'capture')
    panel = z['E3']
    check(panel['truth'] == dict(FREE=366, CONTACT=59, PENETRATION=223)
          and panel['V3']['unsafe_pass'] == 13, 'panel')
    for row in panel['readouts'].values():
        check((row['queries'], row['fixed'], row['normal_pass']) == (60, 13, 425), 'queries')
    check(z['F']['usage']['S4']['histogram'] == [1251, 672, 21, 0, 0], 'retention')
    for world in z['F']['worlds'].values():
        for src in world['policies']['bounded']['sources'].values():
            for row in src.values():
                check(row['proofs'] == row['valid'], 'arrival violations')
    g, h = z['G']['rows'], z['H']
    check(h['full']['table'] == g['full_only']['table'] == g['half_only']['table']
          and h['full_V3']['table'] == g['full_always_shared']['table'], 'G vs H')
    check(h['stale']['normal_reject'] == 47 and h['stale']['unsafe'] == 10, 'old')
    check(len(h['rows']) == 40 and h['rows'].keys() == h['ties'].keys(), 'policies')
    for tag, row in h['rows'].items():
        t, tie = row['total'], h['ties'][tag]
        check(0 < tie['draw'] <= tie['tied'] <= 108, 'boundary')
        for field in ('event', 'layout'):
            for k, v in row[field].items():
                check(isclose(sum(v), t[k], abs_tol=1e-9), tag+' '+field+' '+k)
        check(isclose(t['free']+t['contact']+t['danger']+t['unknown'], 648)
              and isclose(t['v3_fixes']+t['v3_unsafe'], 13), 'decision counts')
        if tag.endswith('_108'):
            check((t['recovered'], t['fixes'], t['solved'], t['v3_fixes'],
                   t['free'], t['danger'], t['unknown']) == (43, 10, 24, 13, 366, 223, 59), tag)
    check([h['rows'][k+'_54']['total']['v3_fixes'] for k in ('risk', 'H', 'random')]
          == [2, 11, 6.5], 'focal comparison')


if __name__ == '__main__':
    validate(public())
    print('C18 public checks passed: 11 runs, 10 summaries, protocols and key aggregates.')
