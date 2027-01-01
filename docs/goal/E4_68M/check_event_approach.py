"""Audit M74's signed-query predictions, their interventions, and data lineage."""
from check_reference import data, require, lineage, receipt
from check_event_field import summary, close
from check_event_scale import difference


def main():
    job = 'approach1'
    p = data(job)
    lineage(p, core='scaledcore1', taps='taps1', site='site1', cache='scaleobs1', inputs='expand1')
    require(receipt(job)['hashes']['direction.npz'] == p['files']['direction.npz'], 'private hash')
    require(receipt('test87')['exit'] == 0, 'regression')
    base = data('scaledcore1')
    require(len(p['fits']) == 9 and all(len(v) == 4 and all(b < 1.e-6 and 0 <= d <= 1.+1.e-9
            for a, b, c, d in v) for v in p['fits'].values()), 'convergence')
    require(p['swaps'] == base['swaps'] and p['alt'] == base['alternates'] and
            p['group'] == base['group'] and p['sites'] == [r[1:] for r in base['sites']], 'pairing')
    good = [i for i, v in enumerate(p['alt']) if v >= 0]
    complete = [i for i, (pos, neg) in enumerate(p['sites']) if pos and neg]
    groups = [p['group'][good[i]] for i in complete]
    require(len(good) == 58 and len(complete) == 55 and len(set(groups)) == 10, 'power')
    print('group counts (pairs, components) at two mass levels')
    for j in range(2):
        hits = [i for i, v in enumerate(p['flags']) if v[j]]
        print(len(hits), len({p['group'][good[i]] for i in hits}))
    for k, m in p['methods'].items():
        curve = p['curves'][k]
        require(len(curve['parts']) == 11 and sum(r[1] for r in curve['parts']) == 39, k)
        for _, n, b, l, u, v in curve['parts']:
            close([b*n+u*(39-n), l*n+v*(39-n)], [39*x for x in curve['overall']])
        if k in ('geometry', 'radial'):
            old = base['paths']['geometry' if k == 'geometry' else 'plain']
            require(old['errors'] == m['alarm'], k)
            close(old['natural'], summary([m['gap'][i]-d for i, d in zip(good, m['other'])],
                                          [p['group'][i] for i in good]))
        require(sum(d > 0 for d in m['gap']) == m['history'] and
                sum(d > 0 and a == 0 for d, (_, a, _, _) in zip(m['gap'], p['swaps'])) ==
                m['request_history'], 'rank')
        record = []
        if k not in ('geometry', 'roll'):
            for source in ('center', 'raw', 'direct'):
                r = m[source]
                effects = r['effects']
                require(len(effects) == 58 and len(r['paired']) == 90, 'denominators')
                values = []
                for i in complete:
                    (a, b), (c, d) = effects[i]
                    values.append(a-max(abs(b), abs(c), abs(d)))
                close(summary(values, groups), r['strict'])
                require(r['rank_after'] == [sum(x > 2*y[j] for x, y in zip(m['gap'], r['paired']))
                                            for j in (0, 1)], 'exchange')
                record.append([r['top'], r['joint'], r['strict'][2], round(r['strict'][1], 5)])
        print(k, m['alarm'], m['request'], m['history'], m['request_history'], m['action'],
              [round(v, 6) for v in curve['overall']], record)
    for key in ('radial', 'absolute', 'action', 'point', 'shared', 'rgbd', 'shifted', 'geometry'):
        print('gain vs', key, *difference(p['curves'][key], p['curves']['signed']))
    print('M74 public checks passed')


if __name__ == '__main__':
    main()
