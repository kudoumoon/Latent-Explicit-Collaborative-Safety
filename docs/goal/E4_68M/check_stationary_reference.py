"""Public M55 checks for the two orderings and the scope of added warnings."""
from math import isclose
from statistics import mean

from check_reference import data, lineage, receipt, require


def compare(a, b):
    require(a.keys() == b.keys() and len(a) > 1, 'paired components')
    delta = {c: a[c]-b[c] for c in a}
    changes = [mean(x for k, x in delta.items() if k != c) for c in delta]
    return mean(delta.values()), min(changes), max(changes)


def verify(job):
    p = data(job)
    lineage(p, conditional='conditionalmotion1', pointset='pointset2', site='site1',
            bank='bundleread1', fit='bundlefit1', owner='fullowner1',
            model='pipeline1', swaps='conswap1')
    old = data('conditionalmotion1')
    require(len(p['fits']) == 8, 'fit modes')
    for f in p['fits'].values():
        require(len(f) == 4 and all(r['it'] <= 200 and r['grad'] < 1.e-5 and
                r['action_count'] and r['spatial_count'] and
                set(r['spatial_hist']+r['action_hist']).issubset(r['histories']) for r in f),
                'fold checks')
    for axis, n, groups, histories, column in [('action', 809, 257, 15, 'macro'),
                                                ('spatial', 17744, 38, 15, 'local')]:
        metric = p['measures'][axis]
        require([metric[k] for k in ('rows', 'groups', 'histories')] == [n, groups, histories],
                'support population')
        scores = metric['scores']
        for k, x in scores.items():
            require(len(x['component']) == 10 and isclose(mean(x['component'].values()), x['macro'])
                    and 0 <= x['better']+x['worse'] <= n and 0 <= x['ties'] <= n, 'ordering')
            if k in ['depth', 'static', 'recent6', 'recent12', 'base', 'motion_rank', 'relation_rank']:
                require(isclose(x['macro'], old['measures'][k][column]), 'M54 reproduction')
        if axis == 'action':
            require(scores['fixed'] == scores['recent12'], 'reference cancellation')
        for k in [metric['reference'], 'unanchored', 'adaptive', 'plain']:
            print(axis, 'anchor minus', k,
                  compare(scores['anchor']['component'], scores[k]['component']))
    for key, t in p['panels'].items():
        ref = old['panels'][key.split('_')[0]+'_post']
        for pop in ['all', 'remote', 'f3']:
            for region in ['all', 'original', 'extra']:
                row = t[pop][region]
                require([a+b-c for a, b, c in zip(ref[pop][region]['alerts'],
                        row['added'], row['lost'])] == row['alerts'], 'alerts')
                if key.endswith('_scope'):
                    require(not any(row['lost']), 'scope')
        require(len(t['changed']) == sum(t['all']['all']['added']+t['all']['all']['lost']),
                'changes')
    print('anchor updates', p['panels']['hy_anchor_scope']['changed'])


if __name__ == '__main__':
    verify('stillref1')
    require(receipt('test64')['exit'] == 0 and len(receipt('test64')['tests']) == 2, 'regression')
