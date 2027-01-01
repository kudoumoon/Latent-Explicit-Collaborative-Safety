"""Reconcile public development counts for M58, no private arrays required."""
from collections import Counter
from check_reference import data, lineage, receipt, require


def verify():
    p = data('pathpref1')
    lineage(p, address='addreffect1', bank='bundleread1', transfer='transfer1',
            density='density1', owner='fullowner1', site='site1', challenge='histchallenge1')
    require(receipt('test67')['exit'] == 0 and receipt('test67')['commit'] ==
            receipt('pathpref1')['commit'], 'regression')
    q, panel = p['points'], p['panel']
    for mode, runs in p['fits'].items():
        require(len(runs) == 4 and all(n and m and t <= 200 and g < 1e-5
                                       for n, m, t, _, g in runs), mode)
    require(sum(q['labels']) == 4065*34, 'labels')
    print('labels, informed, conflicted, minima', q['labels'], q['informative'],
          q['conflict'], q['site_min'], q['action_min'])
    require(q['action_min'] <= q['site_min'], 'bound')
    for mode, rec in q['models'].items():
        totals = [sum(c) for c in zip(*rec['history'])]
        require(totals == rec['totals'] and totals[2] == sum(q['labels'][:2]) and
                sum(totals[:2]) >= q['site_min'] and sum(rec['choice']) == 4065, mode)
        diff = Counter()
        for g, a, b in zip(q['component'], rec['history'], q['models']['six']['history'], strict=True):
            diff[g] += sum(a[:2])-sum(b[:2])
        print(mode, totals, 'vs six by component', sorted(diff.items()))
    for mode, rec in panel.items():
        changes = rec['changes']
        keys = {tuple(r[:2]) for r in changes}
        require(len(keys) == len(changes), mode)
        for group in ['alerts', 'original']:
            delta = Counter(0 if y else 2 if t else 1 for _, a, y, t, _ in changes
                            if group == 'alerts' or a == 0)
            require([v+delta[i] for i, v in enumerate(rec[group])] == panel['base'][group], mode)
        if not mode.endswith('_raw') and mode != 'union':
            require(keys <= {tuple(c[:2]) for c in panel['union']['changes']}, 'envelope')
        if mode in ('base', 'static', 'six', 'twelve'):
            require(changes == data('histchallenge1')['panels'][mode]['changes'], 'M57 replay')
        print(mode, rec['drops'], rec['alerts'], rec['original'])


if __name__ == '__main__':
    verify()
