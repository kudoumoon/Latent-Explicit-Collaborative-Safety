"""M56 public bound and post-hoc join to M23 and M24 using immutable case keys."""
from check_reference import data, lineage, require, receipt


def verify():
    p = data('supportceiling1')
    lineage(p, parent='stillref1', fit='bundlefit1', review='combined1', site='site1')
    m = data('stillref1')
    for pop, by in p['panels'].items():
        for name, t in by.items():
            old = m['panels']['hy_post'][pop][name]
            new = m['panels']['hy_anchor_scope'][pop][name]
            require(old['alerts'] == t['post'] and old['total'] == t['total']
                    and t['added']['actual'] == t['stages'][3] == new['added'], 'reader scope')
            for i in range(3):
                require(t['total'][i] == t['post'][i]+sum(row[i] for row in t['stages'])
                        and t['added']['hy'][i] == sum(row[i] for row in t['stages'][2:]), 'partition')
    require(len(set(tuple(r[:2]) for r in p['rows'])) == len(p['rows']) == 16, 'union')
    for mode, column in [('hy', 4), ('geometry', 5), ('shifted', 6), ('actual', 7), ('union', None)]:
        counts = [0, 0, 0]
        for r in p['rows']:
            if column is None or r[column]:
                counts[0 if r[2] else 2 if r[3] else 1] += 1
        require(counts == p['panels']['all']['all']['added'][mode], 'cases')
    left_f3 = [r for rows in p['gaps'].values() for r in rows if not r[3]]
    require(len(left_f3) == 138 and not any(r[2] for r in left_f3), 'F3 active truth')
    pipe, dense, cond = data('pipescore1'), data('fullscore1'), data('conditionalmotion1')
    require(pipe['model'] == dense['model'] == cond['model'] == m['model'], 'M23 panel')
    require(not any(r[3] for r in m['panels']['hy_m23']['changed']), 'M23 to M46 danger change')
    require(dense['case_columns'] == ['history', 'action', 'component', 'family', 'persistent',
                                      'danger', 'contact', 'point', 'last_sparse', 'last_dense'], 'columns')
    common = {tuple(r[:2]): r for r in dense['cases'] if r[5]}
    only = {(h, a) for c, h, a in pipe['cases']['hy_vs_geometry']['miss']['loss']}
    require(len(common) == 472 and only == {(10, 22)} and not only.intersection(common), 'baseline')
    recovered = {tuple(r[:2]) for r in p['rows'] if r[7] and r[2]}
    require(only <= recovered <= common.keys() | only, 'recovery keys')
    remaining = {k: v for k, v in common.items() if k not in recovered}
    require(len(remaining) == 469 and all(r[1] >= 2 for r in remaining.values()), 'residual')
    print('persistent', sum(r[4] for r in remaining.values()))
    print('variable', [k for k, r in remaining.items() if not r[4]])
    print('dense contacts under static projection', [k for k, r in remaining.items() if r[9] >= 0])
    print('no old movement support or full dense intersection',
          sum(not r[7] and r[9] < 0 for r in remaining.values()))


if __name__ == '__main__':
    verify()
    require(receipt('test65')['exit'] == 0 and len(receipt('test65')['tests']) == 2, 'regression')
