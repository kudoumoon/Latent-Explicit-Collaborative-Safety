"""Recompute M71 response statistics, independent unit counts and transfer totals."""
from statistics import mean
from check_reference import data, receipt, require, lineage


def main():
    p = data('absolute2')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            train='transfer1', exposure='expose1', moment='moment1', taps='taps1', previous='swaplearn1')
    require(receipt('test84')['exit'] == 0 and receipt('test84')['tests'] == [699, 3109], 'tests')
    require(receipt('absolute2')['hashes']['physical.npz'] == p['files']['physical.npz'], 'hash')
    require(len(p['fits']) == 7 and all(len(rows) == 4 and all(x[1] < 1.e-6 for x in rows)
                                        for rows in p['fits'].values()), 'fit')
    require(receipt('absolute1')['exit'] == 1 and receipt('test82')['tests'] == [698, 3108], 'first run')
    cases = p['cases']
    require(len(cases) == len({tuple(v[:3]) for v in cases}) == 90, 'case count')
    require(len({(r[0]//3, r[1]) for r in cases}) == 45, 'event-action count')
    require(all(i//3 == j//3 for i, a, j, *_ in cases), 'group')
    require(sum(r['train_pairs'] for r in p['details']) == 270, 'fold sum')
    full = p['paths']['full']
    def compare(vals, key):
        groups = sorted(set(r[3] for r in cases))
        per = [mean(v for v, r in zip(vals, cases) if r[3] == g) for g in groups]
        loo = [mean(per[:i]+per[i+1:]) for i in range(len(per))]
        record = [mean(vals), mean(per), sum(v > 1.e-10 for v in vals),
                  sum(v < -1.e-10 for v in vals), sum(v > 1.e-10 for v in per),
                  len(groups), min(loo), max(loo)]
        require(all(abs(a-b) < 1.e-9 for a, b in zip(record, full[key])), key)
    compare([r[5] for r in cases], 'pos')
    compare([r[6] for r in cases], 'neg')
    compare([r[5]-r[6] for r in cases], 'contrast')
    compare([r[5]-abs(r[6]) for r in cases], 'strict')
    for col, key in [(5, 'changed_pos'), (6, 'changed_neg')]:
        pre, post = [r[4] > 0. for r in cases], [r[4]-r[col] > 0. for r in cases]
        require([sum(pre), sum(post), sum(a and not b for a, b in zip(pre, post)),
                 sum(b and not a for a, b in zip(pre, post))] == full[key], key)
    require(sum(r[7] > 0. for r in cases) == p['paths']['plain']['changed_pos'][0], 'plain')
    require(abs(p['paths']['static']['crossed'][0]) < 1.e-10, 'static')
    for k in ('geometry', 'global'):
        require(p['paths'][k]['no_nomination'] == 1326, k)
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
    old = data('swaplearn1')
    for key, parent in [('signed', 'full'), ('plain', 'plain'), ('global', 'global'),
                        ('geometry', 'geometry')]:
        for metric in ['changed_pos', 'changed_neg', 'first', 'joint', 'errors']:
            require(p['paths'][key][metric] == old['paths'][parent][metric], (key, metric))
        for panel in ['f3', 'transfer']:
            x = p['curves'][panel][key]['overall']
            y = old['curves'][panel][parent]['overall']
            require(max(abs(a-b) for a, b in zip(x, y)) < 1.e-10, 'parent')
    which = p['alternates']
    require(len(set(which)) == len(which) == 58 and set(which) <= set(range(90)), 'alt')
    for key, rows in p['interventions'].items():
        pairs, dose, gap = rows['response'], rows['fixed'], rows['gap']
        stats = p['paths'][key]
        require(len(pairs) == len(gap) == 90 and len(dose) == 58, key)
        require(sum(q > 0 for q in gap) == stats['changed_pos'][0], key)
        require(sum(max(a, b) < -1.e-10 for a, b in pairs) == stats['negative_both'], key)
        for j, kind in enumerate(['changed_pos', 'changed_neg']):
            require(sum(q > r[j] for q, r in zip(gap, pairs)) == stats[kind][1], key)
        by = {}
        for i, ((px, nx), (py, ny)) in zip(which, dose):
            require(max(abs(px-pairs[i][0]), abs(nx-pairs[i][1])) < 1.e-9, key)
            by.setdefault(cases[i][3], []).append(px-max(abs(nx), abs(py), abs(ny)))
        est = mean(mean(a) for a in by.values())
        require(len(by) == 10 and abs(est-stats['dose'][1]) < 1.e-9, key)
    print('M71 public checks passed')


if __name__ == '__main__':
    main()
