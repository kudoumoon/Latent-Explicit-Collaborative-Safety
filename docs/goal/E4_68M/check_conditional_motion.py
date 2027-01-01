"""Public checks of M53 matched intersections, M54 ordering and decisions."""
from math import isclose
from statistics import mean

from check_reference import data, lineage, receipt, require


def verify():
    x = data('crosssupport1')
    lineage(x, pointset='pointset2', site='site1')
    require(x['sizes'] == [521, 230, 59] and len(x['census']) == 267, 'M53 cases')
    for key in ['different', 'matched', 'identical']:
        rows = [r for r in x['details'] if (r[5] == (key == 'identical'))
                and (key != 'matched' or r[6])]
        panel = x['panels'][key]
        require(len(rows) == panel['comparisons'] and len(set(r[1] for r in rows)) == panel['groups']
                and len(set(r[0] for r in rows)) == panel['histories'], 'overlap')
        for i, mode in enumerate(x['methods']):
            require(isclose(panel['macro'][mode], mean(v[i] for v in panel['components'].values())),
                    'transfer macro')
    require(x['point']['comparisons'] == 809 and x['point']['different'] == 107, 'same site')
    y = data('conditionalmotion1')
    lineage(y, bank='bundleread1', fit='bundlefit1', site='site1', pointset='pointset2',
            owner='fullowner1', model='pipeline1', swaps='conswap1')
    require(len(y['fits']) == 9 and all(len(v) == 4 and all(
        f['grad'] < 1.e-5 and f['it'] <= 200 and f['pairs'] > 0 for f in v)
        for v in y['fits'].values()), 'conditional training')
    for key, result in y['measures'].items():
        require(len(result['component']) == 10 and
                isclose(mean(result['component'].values()), result['macro']) and
                sum(v[-1] for v in result['changes'].values()) == 809, 'M54 ranks')
    for i, key in enumerate(['base', 'depth']):
        require(isclose(y['measures'][key]['macro'], x['point']['macro'][i]), 'M53 replay')
    old = data('pointset2')
    for suffix in ('', '_scope'):
        require(y['panels']['hy_base'+suffix] == old['panels']['hy_joint'+suffix], 'M52 replay')
    for arm, item in y['panels'].items():
        ref = y['panels'][arm.split('_')[0]+'_post']
        for pop in ['all', 'f3', 'remote']:
            for region in ['all', 'original', 'extra']:
                row = item[pop][region]
                require([a+b-c for a, b, c in zip(ref[pop][region]['alerts'],
                        row['added'], row['lost'])] == row['alerts'], 'counts')
                if arm.endswith('_scope'):
                    require(not any(row['lost']), 'withdrawal')
        require(len(item['changed']) == sum(item['all']['all']['added']+item['all']['all']['lost']),
                'changes')
    print('M53 intersections', x['sizes'], 'M54 fits', sum(map(len, y['fits'].values())))
    print('M54 scoped', y['panels']['hy_relation_rank_scope']['changed'])
    for job in ['test62', 'test63']:
        require(receipt(job)['exit'] == 0 and len(receipt(job)['tests']) == 2, 'regression')


if __name__ == '__main__':
    verify()
