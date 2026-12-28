"""Post hoc C22-C2. Keep the acquired columns and ranges fixed when swapping the verifier."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import segment as s


SOURCE = '664f15992784cab7cce1c1237e588a84f135b912d5e7d4b0aad5d9490067aeec'
TAGS = ('spread', 'near', 'H')
BUDGETS = (4, 16, 64, 112)
MODES = ('plain', 'memory')


def gains(first, second):
    a, b = first == 'PASS', second == 'PASS'
    return [int((b & ~a).sum()), int((a & ~b).sum())]


def counts(x):
    p = (x == 'PASS').sum((-3, -2, -1))
    return dict(passes=p.tolist(), verify_on_plain=gains(x[0, 0], x[0, 1]),
                verify_on_memory=gains(x[1, 0], x[1, 1]),
                plan_on_plain=gains(x[0, 0], x[1, 0]), plan_on_memory=gains(x[0, 1], x[1, 1]),
                interaction=int(p[1, 1]-p[1, 0]-p[0, 1]+p[0, 0]),
                layouts=int(((x[1, 1] == 'PASS') & (x[0, 0] != 'PASS')).reshape(12, -1).any(1).sum()))


def rebuild(source):
    start = s.replay.load(source, SOURCE, 'start', ('axes', 'initial', 'grant'))
    plan = s.replay.load(source, SOURCE, 'requests')
    lookup = [f'{arm}_{tag}_{k}__depth' for arm in MODES for tag in TAGS for k in BUDGETS]
    ranges = s.replay.load(source, SOURCE, 'decisions', lookup)
    expected = np.argwhere(start['initial'] == 'UNKNOWN')
    require(len(expected) == 189, 'population')
    ref = s.select_boundary(start['grant'], s.TICKS, 'latest')
    states, need = {}, {}
    for tag in TAGS:
        for n in BUDGETS:
            name = f'{tag}_{n}'
            y = np.tile(start['initial'], (2, 2, 3, 1, 1, 1))
            raw = np.empty((2, 2, 3, len(expected), 3))
            reduced = plan['memory_'+name+'__reachable']
            for a, arm in enumerate(MODES):
                key = arm+'_'+name+'__'
                require(np.array_equal(plan[key+'rows'], expected), 'action ordering')
                for r, (i, side, j) in enumerate(expected):
                    axis = tuple(start['axes'][i, side])
                    q, t = plan[key+'q'][i, side, j], plan[key+'sampled'][i, side, j]
                    require(q == ref[i, side, j] and t == q-.125, 'clock')
                    cols = plan[key+'columns'][r]
                    require(len(cols) == n, 'quota')
                    angles = s.b.THETA[cols]
                    ray = np.column_stack((np.sin(angles), np.cos(angles)))
                    for f in range(3):
                        rho = ranges[key+'depth'][f, r]
                        xy = s.expiry.CAMERA + rho[:, None]*ray
                        # All surface returns of the fixed rig lie in the cylinder extrusion.
                        xyz = np.column_stack((xy, np.ones(n)))
                        for v, mask in enumerate((None, reduced[r])):
                            verdict, record = s.verify(axis, j, q, t, cols, xyz, mask)
                            y[a, v, f, i, side, j] = verdict
                            raw[a, v, f, r] = record
            states[name], need[name] = y, raw
            print(name, flush=True)
    return states, need, expected, ref[tuple(expected.T)]


def main(out, source):
    states, needs, rows, q = rebuild(source)
    decisions = s.d.seal(out/'decisions.npz', states)
    evidence = s.d.seal(out/'evidence.npz', needs)
    saved = s.replay.load(source, SOURCE, 'decisions')
    gap = s.replay.load(source, SOURCE, 'scores', ('gap',))['gap']
    y = np.where(gap < -s.EPS, 'PENETRATION', np.where(gap > s.EPS, 'FREE', 'CONTACT'))
    report = {}
    for name, x in states.items():
        require(not ((x == 'PASS') & (gap < -s.EPS)).any()
                and not ((x == 'REJECT') & (gap >= -s.EPS)).any(), 'incorrect proof')
        for a, arm in enumerate(MODES):
            key = arm+'_'+name+'__'
            old = saved[key+'evidence']
            require(np.array_equal(saved[key+'state'], x[a, a])
                    and np.array_equal(needs[name][a, a, ..., 0], old[..., 0])
                    and np.max(abs(needs[name][a, a, ..., 2]-old[..., 2])) < 1.e-11,
                    'diagonal replay')
            require(np.array_equal(x[a, 0] == 'REJECT', x[a, 1] == 'REJECT')
                    and not ((x[a, 0] == 'PASS') & (x[a, 1] != 'PASS')).any(), 'monotonicity')
            end = saved[key+'end']
            require(np.array_equal(end == 1., x[a, a] == 'PASS'), 'full motion')
            index = (slice(None), *rows.T)
            require(np.array_equal(end[index], np.where(x[a, a][index] == 'PASS', 1., q)),
                    'clock')
        report[name] = {}
        for f, scene in enumerate(s.timed.SCENARIOS):
            matrix = x[:, :, f]
            tables = [[s.clearance.metrics(y[f], v, v)['table'] for v in r] for r in matrix]
            report[name][scene] = dict(tables=tables, **counts(matrix))
    summary = dump(out/'summary.json', dict(policies=report))
    dump(out/'done.json', dict(parent=SOURCE, decisions=decisions, evidence=evidence, summary=summary))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
