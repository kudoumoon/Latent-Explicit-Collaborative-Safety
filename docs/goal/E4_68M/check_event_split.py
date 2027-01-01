"""Reconcile M68 public fold, transfer, and case summaries."""
import json
from check_reference import RESULTS, data, receipt, require, lineage


def main():
    require(receipt('splitroute1')['exit'] == 1 and receipt('test78')['exit'] == 0, 'first attempt')
    p, ref = data('splitroute2'), data('teach1')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            prev='teach1', exposure='expose1', moment='moment1')
    require(receipt('test79')['exit'] == 0 and receipt('test79')['tests'] == [683, 3093], 'tests')
    require(receipt('splitroute2')['hashes']['physical.npz'] == p['files']['physical.npz'], 'hash')
    require(len(p['fits']) == 13 and all(len(rows) == 4 and all(x[1] < 1.e-5 for x in rows)
                                         for rows in p['fits'].values()), 'fit')
    for k, prior in [('local', 'teach'), ('global', 'global_mean'), ('local_plain', 'none'),
                     ('geometry', 'geometry'), ('motion', 'motion')]:
        for field in ('mixed', 'first', 'four', 'joint', 'errors'):
            require(p['paths'][k][field] == ref['paths'][prior][field], (k, field))
    for key, row in p['paths'].items():
        require(row['joint'] <= row['first'] <= row['four'] <= 90 and row['mixed'][2] == 2236, key)
        z = p['changes'][key]
        require(len(z) == len({tuple(r[:2]) for r in z}), key)
        require(p['paths']['global']['joint']+sum(2*r[-1]-1 for r in z) == row['joint'], key)
        require(all((r[5] >= 0. if r[-1] else r[4] >= 0.) for r in z), 'joint alert')
    for panel, size, groups in [('f3', 39, 11), ('transfer', 89, 21)]:
        for key, curve in p['curves'][panel].items():
            require(len(curve['parts']) == groups and sum(r[1] for r in curve['parts']) == size, key)
            for _, n, b, l, u, v in curve['parts']:
                for j, (x, y) in enumerate([(b, u), (l, v)]):
                    require(abs(x*n+y*(size-n)-size*curve['overall'][j]) < 1.e-8, key)
    t = p['transfer']
    require(t['population'] == [94, 450, 17, 2453, 12] and sum(t['quiet']) == 2669, 'scope')
    for key, row in t['panel'].items():
        require(sum(row['quota']) == 132 and sum(row['history']) == 180 and sum(row['action']) == 70, key)
        require(t['micron'][key][2] == 74, 'length sensitivity')
        for j, f in enumerate(['brier', 'nll']):
            require(abs(row[f]-p['curves']['transfer'][key]['overall'][j]) < 1.e-10, key)
        eligible = [v for v in t['examples'] if v['eligible']]
        require(len(eligible) == 4 and sum(x['prob'][key] >= .5 for x in eligible) ==
                row['extra'][0]+row['extra'][2], 'supplements')
        require(sum(key in x['selected'] for x in eligible) == row['quota'][0]+row['quota'][2], key)
    cap = json.loads((RESULTS/'M68_capacity.json').read_bytes())
    for panel, counts, alarm in [
        ('f3', [54, 42, 249, 977, 4], p['paths']['full']['errors']),
        ('transfer', [94, 17, 450, 2453, 12], [t['panel']['full']['alarms'][i] for i in (0, 2, 1, 3, 4)])]:
        for j, k in enumerate(['active', 'both', 'fixed', 'free', 'contact']):
            r = cap[panel][k]
            require(len(r) == 5 and min(r) >= 0 and sum(r) == counts[j] and sum(r[:2]) == alarm[j], k)
    pairs = {tuple(v['key']): v['prob']['full'] for v in eligible}
    from math import exp
    require(len(cap['four']) == len(pairs) == 4, 'coverage')
    for h, j, low, s, high, top in cap['four']:
        require(low <= s <= high <= top and abs(1./(1.+exp(-s))-pairs.pop((h, j))) < 1.e-10, h)
    print('M68 public checks passed')


if __name__ == '__main__':
    main()
