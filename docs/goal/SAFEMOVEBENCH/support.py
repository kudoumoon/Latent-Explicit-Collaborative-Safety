"""Supplementary table recount only. Never supply selected pairs to a policy."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

from wms.safemove import require
from wms.smb import Development
from wms.smb_counterfactual import action_order
from wms.smb_evaluation import references


def tally(d):
    rows = defaultdict(list)
    refs = references(d, 'counterfactual')
    for r in d.roster('counterfactual'):
        rows[r['group']].append((r['scene'], refs[r['trial']]))
    counters = {k: [set(), set(), set()] for k in (
        'any_change', 'change_and_stable', 'opposite', 'opposite_full',
        'opposite_mirrored', 'opposite_off_axis', 'opposite_free_free_arms')}
    for uid, triad in rows.items():
        order = action_order(uid)
        for pair, ((scene, x), (_, y)) in enumerate(combinations(triad, 2)):
            def note(k):
                counters[k][0].add((uid, pair))
                counters[k][1].add(uid)
                counters[k][2].add(scene)

            # Skip STOP and A0. 9 directions for each shorter length, 5 at full.
            # Only opposite BLOCK/FREE transitions count as a reversal.
            for start in (2, 11, 20, 29):
                cells = defaultdict(set)
                for raw in range(start, min(34, start+9)):
                    a, b = x[order.index(raw)], y[order.index(raw)]
                    if a['static_safe'] and b['static_safe']:
                        angles = ((-45, -30, -20, -10, 10) if start == 29 else
                                  (-45, -30, -20, -10, 0, 10, 20, 30, 45))
                        angle = angles[raw-start]
                        cells[a['status'], b['status']].add(angle)
                left, right = cells['BLOCK', 'FREE'], cells['FREE', 'BLOCK']
                if left or right:
                    note('any_change')
                    if cells['FREE', 'FREE']:
                        note('change_and_stable')
                if left and right:
                    note('opposite')
                    if start == 29:
                        note('opposite_full')
                    if any(-i in right for i in left):
                        note('opposite_mirrored')
                    if left-{0} and right-{0}:
                        note('opposite_off_axis')
                    if x[0]['status'] == y[0]['status'] == 'FREE':
                        note('opposite_free_free_arms')
        require(len(triad) == 3, 'triad')
    return dict(pairs=3*len(rows), groups=len(rows), scenes=len({t[0][0] for t in rows.values()}),
                counts={k: dict(pairs=len(p), groups=len(g), scenes=len(s))
                        for k, (p, g, s) in counters.items()})


if __name__ == '__main__':
    print(json.dumps({s: tally(Development(Path(sys.argv[1]), split=s)) for s in ('train', 'dev')},
                     sort_keys=True, indent=2))
