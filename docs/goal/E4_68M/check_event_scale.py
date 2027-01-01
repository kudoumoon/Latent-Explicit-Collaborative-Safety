"""M73. Check all 96 fits and paired readout differences against the releases."""
from statistics import mean
from check_reference import data, receipt, require, lineage
from check_event_field import summary, close

STAGES = ('core', 'linked', 'all')


def verify(stage, size):
    job = 'scaled'+stage+'1'
    p = data(job)
    lineage(p, inputs='expand1', cache='scaleobs1', owner='fullowner1',
            site='site1', moment='moment1', taps='taps1', model='pipeline1')
    require(receipt(job)['hashes']['physical.npz'] == p['files']['physical.npz'], job)
    require(p['stage'] == stage and len(p['counts']) == 4 and
            sum(r[0] for r in p['counts']) == size*3 and
            sum(r[3] for r in p['counts']) == 58*3, 'exposure')
    require('roll' in p['transfer']['panel'], 'roll')
    require(len(p['fits']) == 8 and all(len(rows) == 4 and all(x[1] < 1.e-6 for x in rows)
                                        for rows in p['fits'].values()), 'fit')
    require(len(p['swaps']) == len(p['alternates']) == len(p['group']) == 90, 'pairs')
    good = [i for i, a in enumerate(p['alternates']) if a >= 0]
    groups = [p['group'][i] for i in good]
    require(len(good) == len(p['sites']) == len(p['query']) == 58 and len(set(groups)) == 10, 'units')
    require(all(a+b <= n for n, a, b in p['sites']), 'sites')
    for key, row in p['pairs'].items():
        out = p['paths'][key]
        require(sum(x > 0 for x in row['gap']) == out['rank'], key)
        x = [row['gap'][i] for i in good]
        close(summary([a-b for a, b in zip(x, row['other'])], groups), out['natural'])
        close(summary([a-abs(b) for a, b in zip(x, row['other'])], groups), out['stable'])
        if key in ('geometry', 'broadcast', 'current'):
            require('cells' not in row, key)
            continue
        require(len(row['cells']) == 58, key)
        for c in row['cells']:
            for j in (0, 1):
                for k in (0, 1):
                    require(abs(c[0][j][k]-c[1][j][k]-c[2][j][k]) < 1.e-9, key)
                    require(abs(c[3][j][k]-c[1][j][k]-c[4][j][k]) < 1.e-9, key)
        for i, label in enumerate(['all', 'common', 'residual', 'shift', 'shift_residual']):
            parts = [u[i] for u in row['cells']]
            close(summary([a-b for (a, _), (b, _) in parts], groups), out[label]['dd'])
            close(summary([a-max(abs(x), abs(b), abs(y)) for (a, x), (b, y) in parts], groups),
                  out[label]['strict'])
        close(summary([u[0][0][0]-u[0][1][0]-u[3][0][0]+u[3][1][0]
                       for u in row['cells']], groups), out['increment'])
    c = p['curves']
    require(c['whole']['total'] == [190, 63, 830, 4404, 21], 'whole split')
    for panel, length in [('core', 39), ('extra', 34), ('outside', 89), ('whole', 162)]:
        block = c[panel]
        require(sum(block['total']) == length*34, panel)
        for key, curve in block['methods'].items():
            if panel == 'core' and key in p['paths']:
                require(curve['alarm'] == p['paths'][key]['errors'], key)
            if panel == 'whole':
                for field in ('alarm', 'add'):
                    require(curve[field] == [sum(c[r]['methods'][key][field][j]
                                                for r in ('core', 'extra', 'outside'))
                                              for j in range(5)], key)
            require(sum(r[1] for r in curve['parts']) == length, key)
            for _, n, b, l, u, v in curve['parts']:
                for j, (x, y) in enumerate([(b, u), (l, v)]):
                    require(abs(x*n+y*(length-n)-length*curve['overall'][j]) < 1.e-8, key)
    t = p['transfer']
    for key, row in t['panel'].items():
        require(sum(row['quota']) == 132 and sum(row['history']) == 180 and sum(row['action']) == 70, key)
        require(t['micron'][key][2] == 74, 'length sensitivity')
        if key.startswith('m64_'):
            continue
        for j, f in enumerate(['brier', 'nll']):
            require(abs(row[f]-c['outside']['methods'][key]['overall'][j]) < 1.e-10, key)
        eligible = [v for v in t['examples'] if v['eligible']]
        require(len(eligible) == 4 and sum(x['prob'][key] >= .5 for x in eligible) ==
                row['extra'][0]+row['extra'][2], 'supplements')
    return p


def difference(baseline, new):
    """Positive means lower loss under the new method. Drop scoring components only."""
    u, v = baseline['parts'], new['parts']
    require([i[:2] for i in u] == [i[:2] for i in v], 'paired components')
    for j in (2, 3):
        d = [x[j]-y[j] for x, y in zip(u, v)]
        left = [(sum(d)-x)/(len(d)-1) for x in d]
        yield mean(d), min(left), max(left), sum(x > 0 for x in d), len(d)


def main():
    bank = data('scaleobs1')
    require(all(receipt('scaleobs1')['hashes'][k] == v for k, v in bank['files'].items()), 'bank')
    require(receipt('test86')['exit'] == 0, 'regression')
    outputs = [verify(k, n) for k, n in zip(STAGES, [39, 73, 162])]
    for key in ('swaps', 'alternates', 'group', 'sites', 'query'):
        require(outputs[0][key] == outputs[1][key] == outputs[2][key], key)
    for panel in ['core', 'extra', 'outside', 'whole']:
        block = [p['curves'][panel]['methods'] for p in outputs]
        for k in block[0]:
            print(panel, k, '39 to 162', *difference(block[0][k], block[-1][k]))
    print('M73 public checks passed')


if __name__ == '__main__':
    main()
