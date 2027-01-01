"""Verify M67 receipts, transitions, histories, and group sensitivity."""
from check_reference import data, receipt, require, lineage


def main():
    p, prev = data('teach1'), data('relink1')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            prev='relink1', exposure='expose1', margins='marginal1')
    require(receipt('test77')['exit'] == 0 and receipt('test77')['tests'] == [677, 3087], 'tests')
    require(receipt('teach1')['hashes']['physical.npz'] == p['files']['physical.npz'], 'hash')
    require(len(p['fits']) == 9 and all(len(rows) == 4 and all(x[1] < 1.e-5 for x in rows)
                                        for rows in p['fits'].values()), 'fit')
    require(p['mirror'] == 1841 and len(set(p['family'])) == 11, 'direction and groups')
    for f, val in p['permutations'].items():
        require(val['rows'] == [i for i, fold in enumerate(p['folds']) if fold != int(f)], 'training')
        for k in ('actions', 'sites'):
            rows = val[k]
            require(len(rows) == len(val['rows']) and all(n >= 0 and c % 2 == 0 for n, c in rows)
                    and sum(c for n, c in rows) > 0, 'shuffle')
    base = p['paths']['none']
    ref = prev['paths']['f3']['local']
    require(base['first'] == ref['first'][0] and all(base[k] == ref[k] for k in
            ('errors', 'joint', 'four', 'absent')), 'replay')
    for key, row in p['paths'].items():
        require(row['mixed'][2] == 2236 and row['all'][2] == 137628, key)
        require([sum(v) for v in zip(*row['by_history'])] == row['mixed'], key)
        curve = p['curves'][key]
        require(len(curve['parts']) == 11 and sum(r[1] for r in curve['parts']) == 39, key)
        for _, n, b, l, u, v in curve['parts']:
            for j, (x, y) in enumerate([(b, u), (l, v)]):
                require(abs(x*n+y*(39-n)-39*curve['overall'][j]) < 1.e-8, key)
        seen = set()
        e = base['errors'].copy()
        first, joint = base['first'], base['joint']
        for i, a, cat, old, new, p0, p1, h0, h1 in p['changes'][key]:
            require((i, a) not in seen and 0 <= i < 39 and 0 <= a < 34, 'index')
            seen.add((i, a))
            require((old >= 0.) != (new >= 0.) or h0 != h1, key)
            require(h0 == h1 or (p0 != p1 and cat < 2), 'physical change')
            e[cat] += (new >= 0.)-(old >= 0.)
            first += h1-h0
            joint += h1*(new >= 0.)-h0*(old >= 0.)
        require((e, first, joint) == (row['errors'], row['first'], row['joint']), key)
    print('M67 public checks passed')


if __name__ == '__main__':
    main()
