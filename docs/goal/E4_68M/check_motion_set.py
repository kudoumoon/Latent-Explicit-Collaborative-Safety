"""Reconcile M60 public labels, ensemble comparisons and alarm transitions."""
from check_reference import data, lineage, receipt, require


def verify():
    p = data('lawset1')
    lineage(p, address='addreffect1', bank='bundleread1', transfer='transfer1',
            density='density1', owner='fullowner1', site='site1', challenge='histchallenge1',
            pref='pathpref1', echo='echoswap2')
    require(receipt('test70')['exit'] == 0 and receipt('test70')['commit'] ==
            receipt('lawset1')['commit'], 'regression')
    require(len(p['fits']) == 12 and all(len(v) == 4 and all(r[2] < 1.e-5 for r in v)
            for v in p['fits'].values()), 'optimizers')
    q, alarm = p['points'], p['panel']
    require(alarm['rank_echo_hard']['changes'] ==
            data('echoswap2')['stable']['panel']['echo']['changes'], 'M59')
    b = q['bounds']
    require(b['flexible'] <= b['hard'] <= b['single'], 'oracle hierarchy')
    for name, m in q['models'].items():
        a, f, n, sse, k, partial = [sum(c) for c in zip(*m['rows'])]
        require(a == m['missed'] and f == m['spurious'] and a+f >= b['hard'], name)
        require(n == q['known'] and k == q['variable'] and abs(sse/n-m['brier']) < 1.e-12
                and abs(partial/k-m['active_brier']) < 1.e-12 and sse/n >= b['brier']-1.e-12,
                'Brier')
        require(m['win']+m['tied'] <= q['order'][3] and
                m['both']+m['reverse']+m['rect_tied'] <= q['rectangles'], 'order')
        rec = alarm[name]
        changes = rec['changes']
        for key in ('alerts', 'original'):
            base = alarm['mirror'][key]
            require([v+sum(i == (0 if y else 2 if t else 1) and (key == 'alerts' or j == 0)
                           for _, j, y, t, _ in changes)
                     for i, v in enumerate(rec[key])] == base, 'alerts')
        print(name, int(a), int(f), round(sse/n, 7), m['win'], rec['alerts'])
    for first, other in [('set_full', 'rank_full'), ('set_full', 'set_motion'),
                         ('set_full', 'set_shift'), ('rank_echo', 'rank_echo_hard')]:
        by = [0.]*(1+max(q['component']))
        for g, row, ref in zip(q['component'], q['models'][first]['rows'],
                               q['models'][other]['rows'], strict=True):
            by[g] += row[3]-ref[3]
        print(first, other, 'SSE difference', round(sum(by), 4), 'wins', sum(v < 0 for v in by),
              'delete one', round(sum(by)-max(by), 4), round(sum(by)-min(by), 4))


if __name__ == '__main__':
    verify()
