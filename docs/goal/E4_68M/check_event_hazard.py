"""Check M65 public manifests and paired counts without private inputs."""
from check_reference import data, lineage, receipt, require
from check_event_integral import audit


def main():
    bank, p = data('expose1'), data('hazard1')
    lineage(bank, bank='bundleread1', inputs='expand1')
    require(bank['rows'] == 279 and all(receipt('expose1')['hashes'][k] == v
            for k, v in bank['files'].items()), 'weights')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            prev='moment1', exposure='expose1')
    require(receipt('test75')['exit'] == 0 and receipt('test75')['tests'] == [666, 3076], 'suite')
    require(all(receipt('hazard1')['hashes'][k] == v for k, v in p['files'].items()), 'fits')
    audit(p, 24)
    require(p['replay'] < 1.e-10 and len(p['f3_fit']) == 6 and all(len(rows) == 4 and
            all(v[1] < 1.e-5 for v in rows) for rows in p['f3_fit'].values()), 'folds')
    for name in ('gate', 'geometry', 'motion', 'original'):
        r = dict(p['panel']['m64_'+name])
        require(r.pop('near') == data('moment1')['near'][name] and
                r == data('moment1')['panel'][name], name)
    for name, r in p['physical'].items():
        require(sum(r['first']) == 90 and 0 <= r['joint'] <= r['first'][0] <= r['four'] <= 90
                and r['joint'] <= r['tp']-r['absent'] <= 90 and 0 <= r['absent'] <= 6, name)
        for key in ('sep', 'background'):
            m = r[key]
            require(sum(m['wins']) == m['n'] and sum(m['near_wins']) == m['near'] ==
                    sum(m['weight_order']) and 0 <= m['near'] <= m['n'] <= 90, key)
        for panel in p['removals']:
            best, ref, rand = panel[name]['mean_drop']
            require(best+1.e-12 >= max(ref, rand) and min(ref, rand) >= 0., name)
    import math
    import json
    from check_reference import RESULTS
    caps = json.loads((RESULTS/'M65_capacity.json').read_bytes())
    require([len(row['gaps']) for row in caps] == [10, 4, 1, 6] and
            sum(row['n'] for row in caps) == 111, 'capacity totals')
    for item in caps:
        b, *w = item['rates']
        require(abs(1.-math.exp(-b-math.log(2.)*sum(w))-item['one']) < 1.e-12 and
                item['one'] < .5 and all(0 <= row[2] < .5 for row in item['gaps']), 'bounds')
    panels = json.loads((RESULTS/'M65_component.json').read_bytes())
    for key, panel in panels.items():
        test = key == 'predictions.npz'
        n = 89 if test else 39
        for name, rows in panel.items():
            m = p['panel' if test else 'physical'][name]
            require(len(rows) == (21 if test else 11) and sum(r[1] for r in rows) == n, 'groups')
            for _, count, b, l, u, v in rows:
                for x, y, metric in [(b, u, 'brier'), (l, v, 'nll')]:
                    require(abs(count*x+(n-count)*y-n*m[metric]) < 1.e-9, metric)
    print('M65 public checks passed')


if __name__ == '__main__':
    main()
