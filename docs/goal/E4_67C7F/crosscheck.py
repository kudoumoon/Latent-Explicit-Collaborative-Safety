"""Post-hoc contingency counts of archived labels and predictions, no model fit."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.E4_67C7F_relations.attribution import (
    GEOM, MAPS, USE, check, index, panel, read, sha, slots, trusted_links)


def counts(geom, maps, score):
    gi, mi = index(geom, GEOM), index(maps, MAPS)
    pin = json.loads((score/'summary.json').read_bytes())['private']
    check(sha(score/'private.json') == pin, 'score')
    rec = json.loads((score/'private.json').read_bytes())
    methods = rec['methods']['brier']
    xref = {(r['i'], r['j']): r for r in rec['records']}
    table, cases, histories, groups = Counter(), Counter(), set(), set()
    for i in mi:
        d = panel(geom, gi, i, False)
        truth = trusted_links(maps, i, mi)
        e = d['edge']
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])['count'] > 0
        n = len(e)//390
        for a in np.flatnonzero(USE):
            r = xref[i, a]
            if r['label'] != 'BLOCK':
                continue
            u = r['hit'][0]
            v = r['hit'][methods.index('c4')]
            if u != v:
                k = 'new' if u else 'lost'
                cases[k] += 1
                cases[k+'_original'] += int(a == 0)
                cases[k+'_prior_miss'] += int(not r['alarm'][methods.index('c4')])
                cases[k+'_new_miss'] += int(not r['alarm'][0])
            found, both = 0, 0
            legal = d['q'][a].any(1)
            for k, (s, t) in enumerate(slots(n)):
                if (s+n//2) % n != t:
                    continue
                src = np.flatnonzero(truth[k] >= 0)
                dst = t*390+truth[k, src]
                src = s*390+src
                eligible = legal[src] & y[a, src] & (e[src] == dst[:, None]).any(1)
                ids = dst[eligible]
                found += len(ids)
                both += int(y[a, ids].sum())
                table['both_legal'] += int((legal[ids] & y[a, ids]).sum())
            table.update(addresses=found, both=both, queries=int(found > 0),
                         common_queries=int(both > 0))
            if both:
                histories.add(i)
                groups.add(gi[i]['group'])
    check(table['addresses'] == 1031 and cases['new'] == 3 and cases['lost'] == 21, 'joins')
    table.update(common_histories=len(histories), common_groups=len(groups))
    return dict(shared=table, vs_c4=cases, score=pin, maps=MAPS, geometry=GEOM)


if __name__ == '__main__':
    print(json.dumps(counts(*map(Path, sys.argv[1:])), indent=2))
