"""Post-seal diagnostic. Check nominal edges against independent C3 depth links."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C3_views.model import links as trusted_links, slots
from experiments.E4_67C7F_relations.predict import GEOM, USE, check, index, panel, read, sha

MAPS = '037b147fa830fc637610c3de56cdf7d27e6e9f04bb1e943cc4e0c65c45fde363'


def recovery(edges, truth, n):
    # Only slot pairs at least two steps apart are in the C3 audit.
    pairs = slots(n)
    check(truth.shape == (len(pairs), 390), 'C3 shape')
    comparable = np.zeros(n*390, bool)
    target = np.full(n*390, -1)
    for k, (a, b) in enumerate(pairs):
        if (a+n//2) % n == b:
            rows = slice(a*390, (a+1)*390)
            comparable[rows] = True
            target[rows] = np.where(truth[k] >= 0, truth[k]+b*390, -1)
    known = target >= 0
    recovered = known & (edges == target[:, None]).any(1)
    rolled = edges//26*26+(edges+13) % 26
    wrong = known & ((edges >= 0) & (rolled == target[:, None])).any(1)
    return comparable, known, recovered, wrong


def main(out, geom, maps, folder, pin):
    gi, mi, ix = index(geom, GEOM), index(maps, MAPS), index(folder, pin)
    check(mi.keys() == ix['files'].keys() and ix['geom'] == GEOM, 'split')
    totals = defaultdict(Counter)
    rows = []
    for i, digest in ix['files'].items():
        p = read(folder, i+'.npz', digest)
        d = panel(geom, gi, i, False)
        support = read(geom, i+'.eval.npz', gi[i]['evaluation'])['count'] > 0
        edges = d['edge']
        valid = (edges >= 0).any(1)
        compare, known, found, wrong = recovery(edges, trusted_links(maps, i, mi), len(edges)//390)
        for a in np.flatnonzero(USE):
            legal = d['q'][a].any(1)
            masks = dict(legal=legal, witness=legal & support[a])
            top = p['top'][a, 0]
            masks['chosen'] = np.arange(len(valid)) == top
            if support[a, top]:
                masks['hit'] = masks['chosen']
            item = dict(g=gi[i]['group'], i=i, a=int(a), coverage={}, changes={})
            for name, m in masks.items():
                counts = dict(addresses=int(m.sum()), edge=int(valid[m].sum()),
                              queries=int(m.any()), queries_with_edge=int(valid[m].any()),
                              comparable=int(compare[m].sum()), known=int(known[m].sum()),
                              recovered=int(found[m].sum()), wrong=int(wrong[m].sum()))
                totals[name].update(counts)
                item['coverage'][name] = counts
            for arm in ['wrong_edge', 'wrong_layer', 'direct', 'no_edge', 'self', 'concat']:
                j = ix['methods'].index(arm)
                delta = abs(float(p['risk'][a, 0]-p['risk'][a, j]))
                changed = p['top'][a, j] != top
                flip = (p['risk'][a, 0] >= .5) != (p['risk'][a, j] >= .5)
                v = support[a, top]
                u = support[a, p['top'][a, j]]
                row = dict(n=1, delta=delta, changed=int(changed), flip=int(flip),
                           joint=int(changed and flip), gained=int(v and not u),
                           lost=int(u and not v), risk_changed=int(delta > 1e-10))
                totals[arm].update(row)
                item['changes'][arm] = row
            rows.append(item)
    check(len(rows) == 759 and totals['witness']['queries'] == 105, 'coverage')
    with (out/'private.json').open('x') as f:
        json.dump(rows, f, allow_nan=False)
    with (out/'summary.json').open('x') as f:
        json.dump(dict(pin=pin, maps=MAPS, stats=totals, private=sha(out/'private.json')), f,
                  allow_nan=False)
    print('audited', len(rows), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
