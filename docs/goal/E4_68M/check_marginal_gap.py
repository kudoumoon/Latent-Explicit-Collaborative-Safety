"""Reconcile M61's documented effects from public component summaries."""
import math

from check_reference import data, lineage, receipt, require


def verify():
    p = data('marginal1')
    lineage(p, address='addreffect1', bank='bundleread1', transfer='transfer1',
            density='density1', owner='fullowner1', site='site1', challenge='histchallenge1',
            pref='pathpref1', echo='echoswap2', prior='lawset1')
    require(receipt('test71')['exit'] == 0 and receipt('test71')['commit'] ==
            receipt('marginal1')['commit'], 'regression')
    q, panel = p['points'], p['panel']
    require([sum(r) for r in q['joint']] == data('lawset1')['points']['order'], 'M60 masks')
    require(len(p['fits']) == 6 and all(len(v) == 4 and all(r[2] < 1.e-5 for r in v)
            for v in p['fits'].values()), 'fits')
    for k, row in q['models'].items():
        total = [sum(a) for a in zip(*row['histories'])]
        require(all(math.isclose(x, y) for x, y in zip(total, row['totals'], strict=True)), k)
        swaps = row['swaps']
        require(all(math.isclose(sum(h[j+1] for h in swaps['histories']), v, abs_tol=1.e-8)
                    for j, v in enumerate(swaps['total'])), 'swaps')
        n, sse, donor, mean, pairs, win, swap_win, flip = swaps['total']
        require(mean <= donor+1.e-8 and flip <= pairs and total[2] == n
                and math.isclose(total[3], sse), 'opportunity')
        require(row['pairs']['mixed'][0] == sum(r[-1] for r in q['joint']), 'mixed count')
        rec = panel[k]
        for sub in ('alerts', 'original'):
            delta = [sum(i == (0 if y else 2 if t else 1) and (sub == 'alerts' or a == 0)
                         for _, a, y, t, _ in rec['changes']) for i in range(3)]
            require([a+b for a, b in zip(rec[sub], delta)] == panel['base'][sub], 'changes')
        print(k, round(sse/n, 7), win, round(swap_win, 2), rec['alerts'])
    for ref in ('prior', 'motion', 'shift', 'clock', 'old_set_full'):
        d = [0.]*(max(q['component'])+1)
        for group, a, b in zip(q['component'], q['models']['full']['histories'],
                               q['models'][ref]['histories'], strict=True):
            d[group] += a[3]-b[3]
        print('full vs', ref, sum(x < 0 for x in d), sum(d), sum(d)-max(d), sum(d)-min(d))


if __name__ == '__main__':
    verify()
