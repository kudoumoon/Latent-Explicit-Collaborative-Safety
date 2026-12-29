"""Check published C21 receipts, denominators and matched contrasts without raw scenes."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, key):
    if not condition:
        raise ValueError(key)


def load(task):
    return json.loads((ROOT / f'cx28{task}.json').read_bytes())


def tally(row):
    return row['rejected'], row['passed'], row['unresolved']


def proof(table, key):
    check(sum(table.values()) == 648, key)
    check(not any(table[k] for k in ('PENETRATION_PASS', 'FREE_REJECT', 'CONTACT_REJECT')), key)


def verify():
    names = set()
    for line in (ROOT / 'public.sha256').read_text().splitlines():
        digest, name = line.split()
        check(name not in names and Path(name).name == name, name)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
        names.add(name)
    with (ROOT / 'runs.csv').open() as f:
        rows = list(csv.DictReader(f))
    expected = ['cx28'+s for s in 'a1 i1 b0 b1 b2 b3 b4 c1 d1 d2 d3'.split()]
    check([r['task'] for r in rows] == expected, 'run ledger')
    check([x.split()[0] for x in (ROOT / 'commands.tsv').read_text().splitlines()] == expected,
          'command ledger')
    check([r['task'] for r in rows if r['exit'] != '0'] == expected[3:6], 'failures')
    check(names == {'runs.csv', 'commands.tsv'} |
          {r['task']+'.json' for r in rows if r['exit'] == '0'}, 'summaries')
    a = load('a1')
    check(sum(x['requests'] for x in a.values()) == 30, 'F1')
    for tag in ('BLOCK', 'FREE'):
        x = a['reveal/'+tag]
        check(x['old_strict'] == x['local24_occluded'] == x['expired'] == 6, tag)
        check(sum(x[k] for k in x if k.endswith('_reads')) == 216, tag)
    check(a['reveal/BLOCK']['native48_with_strict'] == 6 and
          a['reveal/BLOCK']['native48_confirmed'] == 5 and
          a['reveal/FREE']['native48_local_conflict'] == 6, 'reveal')
    i = load('i1')
    r = i['pairs']['reverse']
    check(sum(i['sizes'].values()) == 3060 and r['n'] == 13 and
          [r['methods'][m]['both_rank'] for m in ('H', 'swap', 'wrong')] == [3, 4, 6] and
          r['methods']['H']['ordered_with_proof'] == 0, 'history reversal')
    check(i['budget']['H']['requests'] == 1408 and i['budget']['H']['hit']['H'] == 23 and
          i['location']['H']['hits'] == 60 and i['location']['dual_geo']['hits'] == 69, 'address')
    check(load('b0')['max_delta'] == 0., 'sensor')
    b = load('b4')['policies']
    check(len(b) == 179, 'clock arms')
    check([b[k]['fixed']['FREE_PASS'] for k in ('d0_archive_alternate', 'd0_new_alternate',
          'd1_new_alternate', 'd2_new_alternate')] == [67, 203, 203, 67], 'age')
    c = load('c1')
    d = load('d1')['policies']
    check(len(d) == 93, 'static arms')
    for k, result in d.items():
        proof(result['proof'], k)
    for phase, miss, restore, contact in [('full', 28, 1, 0), ('sparse', 10, 23, 5),
                                           ('mirror', 23, 20, 2)]:
        z = c[phase]
        check(z['missed_denominator'] == miss and z['denied_denominator'] == restore+contact,
              phase+' denominator')
        row = d[phase+'__t0_cover_208']
        check(row == d[phase+'__u832_0'] and row['fixes'] == miss and row['restored'] == restore
              and row['retain']['CONTACT_REJECT'] == contact and row['residual'] == 0, phase)
        table = row['proof']
        check((table['PENETRATION_REJECT'], table['FREE_PASS'], table['CONTACT_UNKNOWN'])
              == (262, 329, 57), phase+' proofs')
        check([d[phase+f'__u208_{j}']['proof']['FREE_PASS'] for j in range(4)]
              == [238, 214, 238, 214], phase+' uniform')
    u, v = load('d2')['policies'], load('d3')['policies']
    check((len(u), len(v)) == (92, 54), 'dynamic arms')
    for policies in (u, v):
        for k, row in policies.items():
            check(set(row['outcomes']) == {'inward', 'fixed', 'outward'}, k)
            for scenario in row['outcomes'].values():
                t = scenario['proof']
                proof(t, k)
                check((t['PENETRATION_REJECT'], t['FREE_PASS'],
                       sum(x for name, x in t.items() if name.endswith('_UNKNOWN'))) == tally(row), k)
    for old, clk, base, passed in [('past__', 't0_', (134, 292, 222), [220, 225, 226, 199]),
                                   ('fresh__', 't1_', (134, 325, 189), [275, 283, 284, 283])]:
        key = old+clk
        check(u[key+'cover_416'] == u[old+'u832_0'] and tally(u[key+'cover_416']) == base, key)
        check([v[key+m]['passed'] for m in ('H', 'E', 'margin', 'short')] == passed, key+' weights')
        for t in ('t0_', 't1_'):
            check(u[old+t+'free_H_208'] == v[old+t+'H'] and
                  u[old+t+'cover_208'] == v[old+t+'cover'], 'paired ablation')
    print('C21 OK. 11 ledger entries, 8 summaries, 3 failures. Public aggregate checks only.')


if __name__ == '__main__':
    verify()
