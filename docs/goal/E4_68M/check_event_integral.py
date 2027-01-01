"""Verify development counts, paired controls, losses and operating points."""
from check_reference import data, receipt, require, lineage


def audit(p, n):
    require(p['valid'] == 138734 and p['events'] == 27, 'observations')
    require(p['population'] == [94, 450, 17, 2453, 12] and p['quiet'] == [4, 281, 0, 2376, 8]
            and p['baseline'] == [90, 169, 17, 51, 4], 'cohorts')
    require([r['key'] for r in p['examples']] == [[109, 18], [116, 32], [153, 33], [180, 26]]
            and all(r['eligible'] and not r['fixed'] for r in p['examples']), 'four examples')
    for key, r in p['panel'].items():
        for group, count in [('folds', 4), ('components', 21)]:
            rows = r[group]
            require(len({v[0] for v in rows}) == count and sum(v[1] for v in rows) == 89 and
                    abs(sum(v[1]*v[2] for v in rows)/89-r['brier']) < 1.e-12, key)
        require(sum(r['history']) == 180 and sum(r['action']) == 70, key)
        require(r['extra'][0] == sum(x['prob'][key] >= .5 for x in p['examples']), key)
        require(sum(r['quota']) == 132 and r['quota'][0] ==
                sum(key in x['selected'] for x in p['examples']) and
                r['tie_range'][0] <= r['quota'][0] <= r['tie_range'][1], key)
    require(sum(map(len, p['diagnostics'].values())) == n and all(
        row[1] < 1.e-5 for rows in p['diagnostics'].values() for row in rows), 'fits')


def main():
    p = data('integral1')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', challenge='histchallenge1',
            survive='survive1', address='addreffect1')
    audit(p, 28)
    require(receipt('test73')['exit'] == 0 and receipt('test73')['tests'] == [656, 3066], 'suite')
    table = p['panel']
    require(table['motion']['extra'] == [4, 0, 0, 6, 2] and
            table['full']['extra'] == table['global_mean']['extra'] == [2, 0, 0, 6, 2],
            'alarms')
    require(all(r['quota'][0] == 4 and r['quota'][4] == 8 for k, r in table.items()
                if k != 'constant'), 'ranking')
    for metric in ('nll', 'brier'):
        require(table['global_mean'][metric] < table['geometry'][metric] < table['full'][metric],
                metric)
    delta = {i: n*(v-w) for (i, n, v), (j, m, w) in zip(table['full']['components'],
             table['global_mean']['components']) if (i, n) == (j, m)}
    require(len(delta) == 21 and round(100*delta[17]/sum(delta.values()), 1) == 88.8, 'concentration')
    print('M63 public checks passed')


if __name__ == '__main__':
    main()
