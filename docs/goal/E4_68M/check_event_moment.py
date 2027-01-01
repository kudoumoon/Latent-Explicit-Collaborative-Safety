"""Audit M64 event-level fits and grouped contrasts from public evidence."""
from check_reference import data, receipt, require, lineage
from check_event_integral import audit


def main():
    p = data('moment1')
    lineage(p, inputs='expand1', bank='bundleread1', prev='integral1')
    audit(p, 36)
    require(receipt('test74')['exit'] == 0 and receipt('test74')['tests'] == [660, 3070], 'suite')
    require(p['zero'] == 0 and p['error'] < 1.e-5, 'replay')
    t = p['panel']
    for k in ('global_mean', 'geometry', 'full', 'motion', 'roll'):
        require(t[k] == data('integral1')['panel'][k], k)
    for key, d in p['effects'].items():
        left, right = key.split('_to_')
        delta = [t[left][k]-t[right][k] for k in ('brier', 'nll')]
        require(len(d['components']) == 21, key)
        for x, y, row in zip(t[left]['components'], t[right]['components'], d['components']):
            require(x[:2] == y[:2] and row[0] == x[0] and
                    abs(row[1]-(x[2]-y[2])) < 1.e-10, key)
            for j in range(2):
                require(abs(row[j+1]*x[1]+row[j+3]*(89-x[1])-delta[j]*89) < 1.e-9, key)
    require(all(sum(v) == 74 for v in p['near'].values()), 'length rule')
    require(all(r[3] > 0 and r[4] > 0 for r in p['effects']['motion_to_gate']['components']),
            'gate sensitivity')
    require(t['gate']['extra'] == [3, 0, 0, 4, 2] and t['paired']['extra'] == [3, 0, 0, 7, 3],
            'operating points')
    for j, metric in enumerate(('brier', 'nll')):
        require(t['original'][metric] < t['gate'][metric] < t['motion'][metric], metric)
        require(t['marginal'][metric] < t['paired'][metric] and
                t['both'][metric] < t['interaction'][metric], metric)
        for arm in p['swaps']:
            require(t[arm][metric] < p['swaps'][arm][j], arm)
    print('M64 public checks passed')


if __name__ == '__main__':
    main()
