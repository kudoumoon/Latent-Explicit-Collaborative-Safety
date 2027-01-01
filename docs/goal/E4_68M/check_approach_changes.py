"""Verify paired alarm transitions and multiplicity without releasing sensor arrays."""
import json
from collections import Counter
from check_reference import RESULTS, require, data
from check_event_field import close


def main():
    p = data('approach1')
    t = json.loads((RESULTS/'M74_transitions.json').read_bytes())
    for arm, row in t.items():
        alarms = p['methods'][arm]['alarm']
        ref = p['methods']['radial']['alarm']
        def compact(v):
            return [sum(v[:2]), *v[2:]]
        require(compact(alarms) == [a+b-c for a,b,c in zip(compact(ref), row['up'], row['down'])], arm)
        require(compact(p['methods'][arm]['request']) == row['request'], arm)
        require(compact(alarms) == list(map(sum, zip(*(r[1:] for r in row['groups'])))), arm)
        if arm not in ('radial', 'signed'):
            continue
        for label in ('center', 'raw'):
            m = p['methods'][arm]
            r = m[label]
            e = row[label]
            counts = Counter()
            for i, h, k, a, top, hit, before, other, dp, dn in e['examples']:
                require([h, a, k, a] == p['swaps'][i], 'case')
                close([before-other, dp, dn], [m['gap'][i], *r['paired'][i]])
                if before >= 0. and before-dp < 0. and before-dn >= 0.:
                    counts[h, a] += 1
            print(arm, label, 'P-specific alarm losses by original (history, action)', counts)
            for j, region in enumerate(['P', 'N']):
                lost, gained, down, up = e[region]
                require([lost, gained] == r['lost'][j] and m['history']-down+up == r['rank_after'][j], arm)
    print('M74 transitions agree')


if __name__ == '__main__':
    main()
