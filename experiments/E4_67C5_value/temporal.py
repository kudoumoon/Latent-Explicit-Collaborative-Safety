"""Separate retrospective slot updates from the full-history selection task."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.evaluate import closed, check, EVENTS, H


def compare(x, y):
    gap = x-y
    wins = ((gap > 0)+.5*(gap == 0)).reshape(6, -1).mean(1)
    return dict(n=int(gap.size), wins=int((gap > 0).sum()), ties=int((gap == 0).sum()),
                median_delta=float(np.median(gap)), fold=wins.tolist())


def describe(x):
    return dict(n=int(x.size), nonzero=int(np.count_nonzero(x)), median=float(np.median(x)),
                maximum=float(x.max()))


def main(out, reps):
    a, v = closed(reps, 'audit'), closed(reps, 'signals')
    check(len(a) == len(v) == 168 and all((r['group'], r['event']) ==
          (i//7, EVENTS[i % 7]) for i, r in enumerate(a)), 'scope')
    table = {}
    for key in (*H, 'local', 'projected', 'vae'):
        r = a if key in ('local', 'projected') else v
        x = np.array([row[key] for row in r]).reshape(24, 7, 2, -1)
        for j in range(x.shape[-1]):
            z = x[..., j]
            name = key+('_raw' if j == 0 else '_joint') if key in H else key
            table[name] = {}
            for event, index in (('remove', 1), ('color', 3), ('move', 5)):
                own = z[:, [index, index+1], [0, 1]]
                other = z[:, [index, index+1], [1, 0]]
                color = z[:, [3, 4], [0, 1]]
                table[name][event] = dict(other=compare(own, other), static=compare(own, z[:, 0]),
                    medians=list(map(float, map(np.median, [own, other, z[:, 0]]))))
                if event != 'color':
                    table[name][event]['color'] = compare(own, color)
    changes = {}
    for k in ('raw', 'static', 'zrel', 'zstatic', 'zmax'):
        x = np.array([row[k] for row in a]).reshape(24, 7)
        changes[k] = {name: describe(x[:, j]) for name, j in
                      [('all', slice(None)), ('static', 0), ('interventions', slice(1, None)),
                       ('remove', slice(1, 3)), ('color', slice(3, 5)), ('move', slice(5, 7))]}
    (out/'summary.json').write_text(json.dumps(dict(drift=changes, local=table), allow_nan=False))
    print('prefix controls', changes['zmax']['all'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
