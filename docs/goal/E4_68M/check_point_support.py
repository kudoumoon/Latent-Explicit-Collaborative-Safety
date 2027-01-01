"""Check M52 public prediction counts and equal-weight local comparisons."""
from math import isclose
from statistics import mean

from check_reference import data, lineage, require, receipt


def differences(a, b):
    require(a.keys() == b.keys(), 'different scored components')
    d = {k: a[k]-b[k] for k in a}
    if len(d) < 2:
        return None
    return mean(d.values()), min(mean(x for k, x in d.items() if k != i) for i in d)


def verify(job):
    p = data(job)
    lineage(p, bank='bundleread1', fit='bundlefit1', review='combined1', owner='fullowner1',
            model='pipeline1', swaps='conswap1', site='site1')
    require(receipt('pointset1')['exit'] == 1 and 'done.json' not in receipt('pointset1')['hashes']
            and p['maxcor'] == 32, 'numerical repair lineage')
    require(all(f['it'] <= 200 and f['grad'] < 1.e-5 for arm in p['fits'].values()
                for mode in arm.values() for f in mode), 'optimizer limits')
    old = data('bundleedit1')
    require(sum(len(v) for m in p['fits'].values() for v in m.values()) == 56, 'fit count')
    for arm, metrics in p['audit'].items():
        require(metrics['drift'] < 1e-12, 'unmasked permutation')
        for mode, report in metrics['order'].items():
            if report['groups'] == 0:
                require(report['macro'] is None, 'no support')
                continue
            require(len(report['rows']) == report['groups'] and
                    len({row[0] for row in report['rows']}) == report['histories'] and
                    sum(row[2]*row[3] for row in report['rows']) == report['comparisons'] and
                    isclose(mean(report['values'].values()), report['macro']), 'group arithmetic')
        for mode, report in metrics['edits'].items():
            require(0 <= report['double'] <= report['active'] <= 54, 'deletion')
            for record in report['examples'].values():
                first, kept, removed = record['risk']
                require(max(kept, removed) <= first+1.e-12, 'example monotonicity')
        base = p['panels'][arm+'_post']
        require(base == old['panels'][arm+'_post'], 'M46 panel')
        for mode in [*metrics['edits'], 'max']:
            name = arm+'_'+mode
            require(sum(p['locations'][name]['top']) == 90, 'location roster')
            for family in ['all', 'remote', 'f3']:
                scope = p['panels'][name+'_scope'][family]
                require(sum(scope['all']['lost']) == 0, 'same-arm retention')
                for kind in ('history', 'movement'):
                    n, both, recovered, broken = scope[kind]
                    require(both == base[family][kind][1]+recovered-broken <= n, 'paired gain')
                for i in range(3):
                    require(scope['all']['alerts'][i] == scope['original']['alerts'][i]
                            + scope['extra']['alerts'][i], 'request split')
    order = p['audit']['hy']['order']
    for key, row in order.items():
        print('joint minus', key, 'macro and worst deletion',
              differences(order['joint']['values'], row['values']))


if __name__ == '__main__':
    verify('pointset2')
