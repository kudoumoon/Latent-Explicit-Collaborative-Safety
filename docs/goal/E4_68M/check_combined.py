"""Offline consistency checks for M46. Only the public Git records are needed."""
from check_reference import data, require, receipt, reconcile, lineage


def verify(fit='combined1', score='combscore1'):
    a, b = data(fit), data(score)
    lineage(a, fit='turnfit2', score='turnscore1', oldfit='alignedfit1', model='pipeline1',
            transfer='transfer1', density='density1')
    lineage(b, training=fit, swaps='conswap1', model='pipeline1', owner='fullowner1', site='site1')
    require(receipt(fit)['commit'] == receipt(score)['commit'], 'version')
    reconcile(b['panels'])
    require(len(a['names']) == len(set(a['names'])) == len(b['locations']) == 42, 'roster')
    for key in a['names']:
        loc = b['locations'][key]
        require(sum(loc['top']) == 90 and all(sum(v[j] for v in loc['by_component'].values())
                == n for j, n in enumerate(loc['top'])), 'location count')
        if key.endswith(('_post', '_geo', '_wrong', '_ties')):
            require(a['totals'][key]['rows'] >= a['totals'][key]['sites'], 'unique sites')
    for name, item in b['changes'].items():
        method, base = name.split('__')
        group = item['result']['all_all']
        require(group['pairs'] == 349, 'pair coverage')
        changes = item['changes']
        require(len(changes) == len({tuple(v[:2]) for v in changes}), 'duplicate action')
        for gained, new in [('gained', 1), ('lost', 0)]:
            for role in ('danger', 'contact', 'free'):
                count = sum(1 for h, k, alert, danger, contact in changes if alert == new and
                            role == ('danger' if danger else 'contact' if contact else 'free'))
                require(count == group[gained][role], 'individual changes '+name)
                if method.endswith('_post') and base.endswith('_pre') and new:
                    require(count == 0, 'added support '+name)
        for k in ('all', 'original'):
            methods = b['panels']['all'][k]['methods']
            row = item['result']['all_'+k]
            for role, field in [('danger', 'hit'), ('free', 'false_free'), ('contact', 'false_contact')]:
                require(methods[method][field]-methods[base][field] ==
                        row['gained'][role]-row['lost'][role], name)
    for arm, item in b['overlap'].items():
        for label, right in [('fixed', True), ('broken', False)]:
            sets = []
            for stage in ('pre', 'post'):
                key = f'{arm}_learned_{stage}__{arm}_mirror_{stage}'
                sets.append({(h, k) for h, k, alert, y, c in b['changes'][key]['changes']
                             if (alert == y) == right})
            pre, post = sets
            for k, expected in [('both', pre & post), ('pre_only', pre-post), ('post_only', post-pre)]:
                require(expected == {tuple(v[:2]) for v in item[label][k]}, 'overlap')
        print(arm, 'learned vs mirror', item)


if __name__ == '__main__':
    verify()
