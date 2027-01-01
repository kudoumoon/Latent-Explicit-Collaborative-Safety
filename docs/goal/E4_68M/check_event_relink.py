"""Validate public paired records and the layer-wise conclusions in M66."""
import json
from check_reference import RESULTS, data, receipt, require, lineage


def main():
    p = data('relink1')
    lineage(p, inputs='expand1', bank='bundleread1', owner='fullowner1', site='site1',
            prev='moment1', exposure='expose1', prior='hazard1')
    require(receipt('test76')['exit'] == 0 and receipt('test76')['tests'] == [671, 3081], 'tests')
    require(all(receipt('relink1')['hashes'][k] == v for k, v in p['files'].items()), 'artifacts')
    paired = json.loads((RESULTS/'M66_paired.json').read_bytes())
    for panel, filename, n, count in [('expanded', 'predictions.npz', 89, 21),
                                      ('f3', 'physical.npz', 39, 11)]:
        old = paired[filename]
        diag = p['fits'][panel]
        require(len(diag) == 12 and all(len(v) == 4 and all(r[1] < 1.e-5 for r in v)
                                          for v in diag.values()), 'optimisation')
        for key, row in p['curves'][panel].items():
            require(len(row['parts']) == count and sum(r[1] for r in row['parts']) == n, key)
            for _, nh, b, l, u, v in row['parts']:
                for j, (part, rest) in enumerate([(b, u), (l, v)]):
                    require(abs(part*nh+rest*(n-nh)-row['overall'][j]*n) < 1.e-8, key)
            if panel == 'expanded':
                r = p['panel'][key]
                require(abs(r['brier']-row['overall'][0]) < 1.e-10 and
                        abs(r['nll']-row['overall'][1]) < 1.e-10, key)
                require(sum(r['action']) == 70 and sum(r['history']) == 180 and
                        sum(r['quota']) == 132, key)
        for key in ('frozen', 'full', 'shared', 'local', 'local_shift', 'local_roll'):
            row = old[key]
            changes = row['changes']
            require(len({tuple(c[:2]) for c in changes}) == len(changes), 'duplicates')
            x, y = [0]*5, [0]*5
            for _, _, cat, pre, post, _, _, cap in changes:
                require((pre >= 0.) != (post >= 0.) and post <= cap+1.e-10, 'transition')
                (x if post >= 0. else y)[cat] += 1
            require(x == row['restored'] and y == row['lost'], key)
            net = [a+b-c for a, b, c in zip(old['prior'], x, y)]
            metrics = p['paths'][panel][key]
            require(sum(row['capped'][:2]) == metrics['impossible'], key)
            if panel == 'expanded':
                net[1], net[2] = net[2], net[1]
                require(p['panel'][key]['alarms'] == net, key)
            else:
                require(metrics['errors'] == net and sum(metrics['first']) == 90 and
                        metrics['joint'] <= metrics['first'][0] <= metrics['four'] <= 90, key)
    ref = data('hazard1')['panel']['full']
    require(ref.pop('near') == [70, 0, 4] and p['panel']['m65_full'] == ref, 'reference')
    require(p['paths']['expanded']['frozen']['impossible'] == 13, 'cap')
    print('M66 public checks passed')


if __name__ == '__main__':
    main()
