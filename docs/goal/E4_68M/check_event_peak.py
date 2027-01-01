"""Reconcile M69 public summaries with the M68 frozen precursor."""
from check_reference import data, receipt, require, lineage


def main():
    p, ref = data('peak1'), data('splitroute2')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            prev='splitroute2', exposure='expose1', moment='moment1')
    require(receipt('test80')['exit'] == 0 and receipt('test80')['tests'] == [688, 3098], 'tests')
    require(receipt('peak1')['hashes']['physical.npz'] == p['files']['physical.npz'], 'hash')
    require(len(p['fits']) == 15 and all(len(rows) == 4 and all(x['error'] < 1.e-6 and
            min(x['raw'][1:]) >= 0. for x in rows) for rows in p['fits'].values()), 'fit')
    for k, row in p['paths'].items():
        src = 'full' if k == 'original' else k.rsplit('_', 1)[0]
        if src != 'open':
            old = ref['paths'][src]
            require(row['first'] == old['first'] and row['four'] == old['four'], k)
        require(row['joint'] <= row['first'] <= row['four'] <= 90 and
                row['effective_four'] <= row['four'] and row['removed'] <= row['joint'], k)
        if k.endswith('peak'):
            require(row['effective_four'] == row['direct'], 'unique maximal contribution')
    for k, cap in p['cap'].items():
        for panel, values in cap.items():
            require(values[0] >= values[1] >= values[2] >= 0, k)
            if panel == 'f3':
                require(96-sum(p['paths'][k]['errors'][:2]) == values[0], k)
            else:
                a = p['transfer']['panel'][k]['alarms']
                require(111-a[0]-a[2] == values[0], k)
        changes = p['changes'][k]
        require(len(changes) == len({tuple(r[:2]) for r in changes}), k)
        require(all((x >= 0.) != (y >= 0.) for *_, x, y in changes), k)
        require(p['paths']['original']['joint']+sum((y >= 0.)-(x >= 0.)
                for i, a, pt, cls, x, y in changes if cls == 0) == p['paths'][k]['joint'], k)
    for panel, size, groups in [('f3', 39, 11), ('transfer', 89, 21)]:
        for key, curve in p['curves'][panel].items():
            require(len(curve['parts']) == groups and sum(r[1] for r in curve['parts']) == size, key)
            for _, n, b, l, u, v in curve['parts']:
                for j, (x, y) in enumerate([(b, u), (l, v)]):
                    require(abs(x*n+y*(size-n)-size*curve['overall'][j]) < 1.e-8, key)
    t = p['transfer']
    require(t['panel']['original'] == ref['transfer']['panel']['full'], 'frozen results')
    for k in ['full', 'roll']:
        require(t['panel'][k] == t['panel'][k+'_both'], 'alias')
    for key, row in t['panel'].items():
        require(sum(row['quota']) == 132 and sum(row['history']) == 180 and sum(row['action']) == 70, key)
        require(t['micron'][key][2] == 74, 'length sensitivity')
        for j, f in enumerate(['brier', 'nll']):
            require(abs(row[f]-p['curves']['transfer'][key]['overall'][j]) < 1.e-10, key)
        eligible = [v for v in t['examples'] if v['eligible']]
        require(len(eligible) == 4 and sum(x['prob'][key] >= .5 for x in eligible) ==
                row['extra'][0]+row['extra'][2], 'supplements')
        if key in p['paths'] and key != 'original':
            dom = p['dominance'][key.rsplit('_', 1)[0]]
            for x, y in zip(eligible, dom):
                require(x['key'] == y['key'], key)
                if x['prob'][key] >= .5:
                    require(y['free'] <= row['extra'][3] and y['contact'] <= row['extra'][4], key)
    print('M69 public checks passed')


if __name__ == '__main__':
    main()
