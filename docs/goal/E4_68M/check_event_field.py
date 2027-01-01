"""Recompute M72 grouped paired interventions using public sealed summaries."""
from statistics import mean
from check_reference import data, receipt, require, lineage


def summary(v, groups):
    g = [mean(t for t, i in zip(v, groups) if i == j) for j in sorted(set(groups))]
    rem = [mean(g[:i]+g[i+1:]) for i in range(len(g))]
    return [mean(v), mean(g), sum(t > 1.e-10 for t in v), sum(t < -1.e-10 for t in v),
            sum(t > 1.e-10 for t in g), len(g), min(rem), max(rem)]


def close(u, v):
    require(len(u) == len(v) and max(abs(a-b) for a, b in zip(u, v)) < 1.e-9, 'summary')


def main():
    p = data('field2')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            train='transfer1', exposure='expose1', moment='moment1', taps='taps1')
    require(receipt('test85')['exit'] == 0 and receipt('test85')['tests'] == [705, 3115], 'tests')
    require(receipt('field2')['hashes']['physical.npz'] == p['files']['physical.npz'], 'hash')
    require(receipt('field1')['exit'] == 1 and receipt('test83')['tests'] == [704, 3114], 'failed job')
    require('roll' in p['transfer']['panel'], 'roll')
    require(len(p['fits']) == 8 and all(len(rows) == 4 and all(x[1] < 1.e-6 for x in rows)
                                        for rows in p['fits'].values()), 'fit')
    require(len(p['swaps']) == len(p['alternates']) == len(p['group']) == 90, 'pairs')
    good = [i for i, a in enumerate(p['alternates']) if a >= 0]
    groups = [p['group'][i] for i in good]
    require(len(good) == len(p['sites']) == len(p['query']) == 58 and len(set(groups)) == 10, 'units')
    require(all(a+b <= n for n, a, b in p['sites']), 'sites')
    for key, row in p['pairs'].items():
        out = p['paths'][key]
        require(sum(x > 0 for x in row['gap']) == out['rank'], key)
        x = [row['gap'][i] for i in good]
        close(summary([a-b for a, b in zip(x, row['other'])], groups), out['natural'])
        close(summary([a-abs(b) for a, b in zip(x, row['other'])], groups), out['stable'])
        if key in ('geometry', 'broadcast'):
            require('cells' not in row, key)
            continue
        require(len(row['cells']) == 58, key)
        for c in row['cells']:
            for j in (0, 1):
                for k in (0, 1):
                    require(abs(c[0][j][k]-c[1][j][k]-c[2][j][k]) < 1.e-9, key)
                    require(abs(c[3][j][k]-c[1][j][k]-c[4][j][k]) < 1.e-9, key)
        for i, label in enumerate(['all', 'common', 'residual', 'shift', 'shift_residual']):
            parts = [u[i] for u in row['cells']]
            close(summary([a-b for (a, _), (b, _) in parts], groups), out[label]['dd'])
            close(summary([a-max(abs(x), abs(b), abs(y)) for (a, x), (b, y) in parts], groups),
                  out[label]['strict'])
        close(summary([u[0][0][0]-u[0][1][0]-u[3][0][0]+u[3][1][0]
                       for u in row['cells']], groups), out['increment'])
    for panel, size, groups in [('f3', 39, 11), ('transfer', 89, 21)]:
        for key, curve in p['curves'][panel].items():
            require(len(curve['parts']) == groups and sum(r[1] for r in curve['parts']) == size, key)
            for _, n, b, l, u, v in curve['parts']:
                for j, (x, y) in enumerate([(b, u), (l, v)]):
                    require(abs(x*n+y*(size-n)-size*curve['overall'][j]) < 1.e-8, key)
    t = p['transfer']
    for key, row in t['panel'].items():
        require(sum(row['quota']) == 132 and sum(row['history']) == 180 and sum(row['action']) == 70, key)
        require(t['micron'][key][2] == 74, 'length sensitivity')
        for j, f in enumerate(['brier', 'nll']):
            require(abs(row[f]-p['curves']['transfer'][key]['overall'][j]) < 1.e-10, key)
        eligible = [v for v in t['examples'] if v['eligible']]
        require(len(eligible) == 4 and sum(x['prob'][key] >= .5 for x in eligible) ==
                row['extra'][0]+row['extra'][2], 'supplements')
    print('M72 public checks passed')


if __name__ == '__main__':
    main()
