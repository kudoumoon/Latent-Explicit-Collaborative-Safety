"""Recompute summary, motion scores and observation equivalence from public evidence."""
from pathlib import Path
import json
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest, records
from .mechanism import track
from .run import occupied, score, state


def recount(root):
    histories = records(root/'histories.jsonl')
    rows = records(root/'actions.jsonl')
    check(len(histories) == 120, 'count')
    lookup = {(h['meta']['seed'], h['meta']['world']): h for h in histories}
    manifest = {name: h for h, name in
                (line.split() for line in (root/'private.sha256').read_text().splitlines())}
    check(len(lookup) == len(manifest) == 120, 'identity')
    for r in rows:
        h = lookup[r['seed'], r['world']]
        check(manifest[h['archive']] == h['sha256'], 'file reference')
        check(digest(''.join(h['hashes']).encode()) == h['prefix'] == r['prefix'], 'prefix')
        solids = h['meta']['solids']
        check(state(r['true_gap']) == r['truth'], 'truth')
        for j, src in enumerate(r['sources']):
            point, label = np.array(r['centers'][j]), r['evidence'][j]
            check(occupied(solids[-1], point) == label['now'] == r['bits'][j], 'occupancy')
            if src is not None:
                check(occupied(solids[src['tick']], point) == label['before']
                      and label['margin'] >= .01, 'old source')
            path_points = [tuple(t[j][int(point[1] < 0)]) for t in h['pointers']]
            values = np.asarray(path_points, dtype=[('n', '<u2'), ('distance', '<f8')])
            result = track(values)
            for name in ('model', 'slope'):
                check(result[name] == r['alarms'][name][j], 'motion')
            for t, value in enumerate(result['per_frame']):
                check(value == r['alarms'][f'frame_{t}'][j], 'shortcut')
    summary = score(rows)
    check(summary == json.loads((root/'summary.json').read_text()), 'recount')
    for cases in (('both', 'blind_A', 'blind_B'), ('blind_A', 'blind_B')):
        group = [r for r in rows if r['world'] in cases]
        print(cases, len(group), 'first frame joint hits',
              sum(r['alarms']['frame_0'] == r['bits'] for r in group))
    print('Saturated', [k for k, v in summary['arms'].items() if v.get('saturated')])


if __name__ == '__main__':
    recount(Path(sys.argv[1]))
