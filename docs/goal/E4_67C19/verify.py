"""C19 public checks and optional, read-only crosswalk of archived G and V3 decisions."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = dict(A='value', B1='motion', B2='motion', C='residual', D0='bridge', D1='bridge2',
            D2x='bridge2', DA='adapter', D2='adapter', D3='transfer', E1='expiry',
            E2x='expiry', E2='endpoint', F='opportunity', G='joint')
FAILED = {'D0', 'D2x', 'E2x'}


def check(ok, name):
    if not ok:
        raise ValueError(name)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public():
    files = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ')
        check(name not in files and digest(ROOT/name) == pin, name)
        files.add(name)
    expected = {k+'/runs.csv' for k in PLAN} | {
        k+'/summary.json' for k in PLAN if k not in FAILED | {'D1'}}
    check(files == expected | {'commands.tsv'}, 'file coverage')
    tasks, data = {}, {}
    for k, plan in PLAN.items():
        with (ROOT/k/'runs.csv').open() as f:
            row, = csv.DictReader(f)
        check(row['task'] not in tasks and row['start_utc'] <= row['end_utc']
              and row['exit'] == ('1' if k in FAILED else '0')
              and row['device'] == ('gpu1' if k in {'D2', 'D2x'} else 'cpu')
              and row['evidence'] == ('log' if k in FAILED else 'done.json')
              and row['protocol_sha256'] == digest(ROOT/(plan+'.md'))
              and len(bytes.fromhex(row['commit'])) == 20
              and all(len(bytes.fromhex(v)) == 32 for a, v in row.items() if a.endswith('_sha256')), k)
        tasks[row['task']] = row
        if k+'/summary.json' in expected:
            data[k] = json.loads((ROOT/k/'summary.json').read_text())
    with (ROOT/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    check(len(commands) == len(tasks) == 15 and {c['job'] for c in commands} == set(tasks), 'jobs')
    for c in commands:
        args = c['arguments'].split()
        for i, a in enumerate(args):
            if a.startswith('C19/'):
                p = tasks['cn28'+a[4:]]
                check(p['exit'] == '0' and p['end_utc'] <= tasks[c['job']]['start_utc'], 'parent')
                if i+1 < len(args) and len(args[i+1]) == 64:
                    pin = {'cn28d2': data['DA']['original'],
                           'cn28d2r': '38268ab4dbe9e6af04b8afd16a1114f47b36bd4c8b79790b1d3aa0f2104930f2'}
                    check(args[i+1] == pin.get(c['job'], p['evidence_sha256']), 'input hash')
    check(data['D2']['histories'] == data['DA']['checked'] == data['E1']['histories'] == 108
          and data['D2']['shape'] == [4, 30, 52, 2048] and data['D2']['dtype'] == 'torch.bfloat16',
          'completeness')
    a = data['A']['V3']['policies']
    check(a['risk_18']['fix'] == 4 and a['H_18']['fix'] == a['raw_H_18']['fix'] == 13, 'A')
    b = data['B2']['retention']['all']
    check(sum(b['totals'][k] for k in ('verified', 'other_node', 'fine_only', 'elsewhere', 'no_grid'))
          == data['B1']['eligible'] == 775 and b['totals']['verified'] == 19, 'B')
    c = data['C']['C18']['scopes']['empty']
    check(c['first']['empty_H'] == c['first']['min_gap'] == 17 and c['fixed']['H'] == 12, 'C')
    for view, baseline, product in [('full', (28, 1), (28, 1)), ('sparse', (5, 14), (8, 20)),
                                    ('mirror', (4, 11), (18, 9))]:
        d, f = data['D3'][view]['V3'], data['F'][view]
        check(d['start'] == f['start'] and d['policies']['H_18'] == f['policies']['H_18'], view)
        for mode, pair in [('H_18', baseline), ('product_H_18', product)]:
            m = f['policies'][mode]
            check((m['fix'], m['recover']) == pair and m['rows'] == 54 and m['new_harm'] == 0, mode)
            check(m['PENETRATION_PASS'] + m['fix'] == d['start']['unsafe']
                  and m['FREE_REJECT'] + m['CONTACT_REJECT'] + m['recover']
                  == d['start']['normal_reject'], 'D/F accounting')
    g = data['G']
    check(g['initial'] == 105 and g['ideal_free'] == g['actions'] == 648, 'G initial')
    check(max(sum(p) for p in g['frontier']) == 198 and [21, 174] in g['frontier'], 'frontier')
    check(g['policies']['both_H']['extra'] == [21, 155]
          and g['policies']['risk']['extra'] == [15, 112], 'G forecasts')
    for name, result in g['policies'].items():
        check(isclose(result['cost'], {'skip': 0, 'full': 108}.get(name, 54)), 'G cost')
        for i, extra in enumerate(result['extra']):
            check(isclose(extra, sum(v[i] for v in result['family'])), 'G family')
        for world, table in result['worlds'].items():
            cert = data['E2']['policies'][world]
            check(isclose(sum(table.values()), 648) and min(table.values()) >= 0
                  and table['FREE_REJECT'] == table['CONTACT_REJECT'] == table['PENETRATION_PASS'] == 0,
                  'G proof')
            block, passed = result['extra']
            check(isclose(table['PENETRATION_REJECT'], 105+block)
                  and isclose(table['FREE_PASS']+table['CONTACT_PASS'], passed), 'G gains')
            if name == 'full':
                check(table == cert['wide_1_exact']['table'] == cert['wide_1_4']['table']
                      == cert['wide_1_16']['table'] and cert['wide_1_exact']['unresolved'] == 222
                      and cert['narrow_1_exact']['normal_pass'] == cert['wide_2_exact']['normal_pass'] == 0,
                      'E/G consistency')
    print('OK: 15 runs, 3 failed attempts, 11 summaries, 29 G policies across three futures')
    return tasks


def crosswalk(tasks, paths):
    """Post hoc checks. Provide C18-E3, C19-A and C19-G output directories in that order."""
    import numpy as np

    def receipt(path, pin):
        check(digest(path/'done.json') == pin, 'receipt')
        return json.loads((path/'done.json').read_text())

    def load(path, meta, name):
        file = path/(name+'.npz')
        check(digest(file) == meta[name], name)
        return np.load(file, allow_pickle=False)

    e3, a, g = paths
    meta = receipt(g, tasks['cn28g1']['evidence_sha256'])
    old = receipt(e3, meta['estimates'])
    train = receipt(a, meta['learned'])
    with load(e3, old, 'observed') as obs, load(g, meta, 'decisions') as dec:
        v3, base, updated = obs['base'], dec['base'], dec['updated']
        change = (updated != base)
        check(change.sum() == 321 and (base[change] == 'UNKNOWN').all()
              and (updated[change] == v3[change]).all(), 'V3 overlap')
        conflicts = np.argwhere((base == 'REJECT') & (v3 == 'PASS'))
        check(conflicts.tolist() == [[86, 0, 2]], 'coarse alone')
    with load(g, meta, 'requests') as req, load(a, train, 'forecast') as scores:
        check(req['coverage'].all() and (req['known'] == (base == 'REJECT')).all(), 'mask')
        for name in scores.files:
            score = ((~req['known'])*scores[name][..., 0]).sum((1, 2)).reshape(3, 36)
            cut = np.sort(score, axis=1)[:, 18:19]
            win, tie = score > cut, score == cut
            weights = win+tie*(18-win.sum(1, keepdims=True))/tie.sum(1, keepdims=True)
            check(np.array_equal(req['both_'+name], weights.ravel()), 'mq '+name)
    print('OK: all 321 extra decisions agree with V3, one earlier coarse correction, five mq rankings')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crosswalk', nargs=3, type=Path, metavar=('C18_E3', 'C19_A', 'C19_G'))
    args = parser.parse_args()
    tasks = public()
    if args.crosswalk:
        crosswalk(tasks, args.crosswalk)
