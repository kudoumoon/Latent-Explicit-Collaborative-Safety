"""C22-E2. Minimum covers for retained physical facts and a separate retrospective bound."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import retain as e
from . import renew as d
from . import segment as b

E1 = '39efd0874c661b3f11205d30f33015a4f92f926273dac2125d37573dc6655c28'
ARMS = [('greedy_0', 'greedy', 0), ('greedy_64', 'greedy', 64)]
ARMS += [(tag+'_16', tag, 16) for tag in e.TAGS]


def minimum(bits):
    """Rows are shots, columns are required cells. Empty obligations cost zero."""
    n, m = bits.shape
    if not m:
        return np.empty(0, int)
    require(bits.any(0).all(), 'uncoverable target')
    packed = np.unique(np.packbits(bits.T, axis=1), axis=0)
    mat = np.unpackbits(packed, axis=1, count=n).astype(float)
    result = milp(np.ones(n), integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(mat, 1., np.inf), options={'mip_rel_gap': 0.})
    require(result.success and result.status == 0, 'cover optimization')
    chosen = np.flatnonzero(result.x > .5)
    require(np.max(abs(result.x - np.rint(result.x))) < 1.e-7
            and abs(result.fun-len(chosen)) < 1.e-7
            and abs(result.mip_dual_bound-len(chosen)) < 1.e-7
            and bits[chosen].any(0).all(), 'unproven cover')
    return chosen


def agenda(bits, halt, future, k):
    """Preserve all relevant exclusions when possible, then protect brake only."""
    covered = bits.any(0)
    if (halt & ~covered).any():
        return np.empty(0, int), -1, -1
    union = minimum(bits[:, halt | (future & covered)])
    stop = minimum(bits[:, halt])
    mask = union if len(union) <= k else stop
    return mask if len(mask) <= k else np.empty(0, int), len(stop), len(union)


def extend(prefix, order):
    return np.concatenate([prefix, order[~np.isin(order, prefix)]])


def problem(start, plan, replies, f, r):
    i, side, j = plan['rows'][r]
    axis = tuple(start['axes'][i, side])
    cols = plan['columns'][r]
    depth = replies[e.SCENES[f]+'_near_two__xyz'][r]
    halt, path = [np.unpackbits(plan[t][r], count=len(d.grid())).astype(bool) for t in ('halt', 'path')]
    if start['grant'][i, side, j, -1]:
        halt[:] = False
    future = path & b.necessary(j, .75, .375)
    cells = np.flatnonzero(halt | future)
    bits = e.exclusions(axis, cols, depth, cells)
    return bits, halt, path, future, cells


def selection(start, plan, replies, old):
    new = {k: old[k] for k in ('first', 'index', 'mandatory')}
    new.update({tag: np.empty_like(old[tag]) for tag in e.TAGS})
    counts = []
    for n, (f, r) in enumerate(old['index']):
        bits, halt, _, future, cells = problem(start, plan, replies, f, r)
        h, p = halt[cells], future[cells]
        prefix, cost, joint = agenda(bits, h, p, 16)
        counts.append((cost, joint, len(prefix)))
        missing = ~bits[prefix].any(0)
        for tag in e.TAGS:
            if tag == 'greedy':
                order = e.greedy(bits, h & missing, p & missing)
            else:
                order = old[tag][n]
            new[tag][n] = extend(prefix, order)
    new['costs'] = np.asarray(counts)
    for tag in e.TAGS:
        require(np.all(np.sort(new[tag], axis=1) == np.arange(64)), 'unique retained columns')
    return new


def hindsight(source, start, plan, replies, new, grant, states):
    """The second response is used below only after every deployable decision is sealed."""
    key = 'outward_near_renew__'
    control = e.read(source, 'followup', [key+'index', key+'columns'])
    xyz2 = e.read(source, 'decisions', (key+'xyz',))[key+'xyz']
    f = e.SCENES.index('outward')
    ids = control[key+'index']
    require(np.array_equal(ids, np.flatnonzero(grant['greedy_64'][f])), 'second request identity')
    results, witness = [], []
    for m, r in enumerate(ids):
        if states['greedy_64'][f, r] != 'PASS':
            continue
        n = np.flatnonzero((new['index'] == (f, r)).all(1)).item()
        i, side, j = plan['rows'][r]
        require(not start['grant'][i, side, j, -1], 'expected new authorization')
        axis = tuple(start['axes'][i, side])
        bits, halt, path, future, cells = problem(start, plan, replies, f, r)
        cols2 = control[key+'columns'][m]
        unexplained = b.necessary(j, .75, .625) & b.possible(axis, cols2, xyz2[m])
        reverse = d.c.reachable(d.grid(), unexplained, future, .25*b.b.V, b.expiry.HALF)
        obligations = bits[:, (halt | reverse)[cells]]
        keep = minimum(obligations)
        # Verify one witness through the original forward algorithm, including stop safety.
        if len(keep):
            residual = b.possible(axis, plan['columns'][r, keep],
                                  replies[e.SCENES[f]+'_near_two__xyz'][r, keep])
        else:
            residual = np.ones_like(path)
        target = d.carry(j, .75, .625, path & residual, .375)
        verdict, _ = b.verify(axis, j, .75, .625, cols2, xyz2[m], np.packbits(target))
        require(not (residual & halt).any() and verdict == 'PASS', 'infeasible witness')
        for name, tag, k in ARMS:
            sufficient = obligations[new[tag][n, :k]].any(0).all()
            require(sufficient == (states[name][f, r] == 'PASS'), 'reverse equivalence')
            require(not sufficient or k >= len(keep), 'upper bound')
        results.append([r, i, side, j, len(keep), *new['costs'][n, :2]])
        witness.append(np.isin(np.arange(64), keep))
    require(len(results) == 61, 'retrospective population')
    return dict(rows=np.array(results), witness=np.stack(witness))


def main(out, source, trial):
    start = e.read(source, 'start', ('axes', 'initial', 'grant'))
    plan = e.subset(e.read(source, 'requests'), 'near_two__')
    response = e.read(source, 'initial', [s+'_near_two__xyz' for s in e.SCENES])
    old = b.replay.load(trial, E1, 'selection')
    require(np.array_equal(plan['rows'], np.argwhere(start['initial'] == 'UNKNOWN'))
            and np.all(plan['q'] == .5) and np.all(plan['t'] == .375)
            and np.array_equal(old['index'], np.argwhere(old['first'] == 'UNKNOWN')), 'ledger')
    result = selection(start, plan, response, old)
    seal = dict(parent=e.PIN, selection_source=E1, selection=b.d.seal(out/'selection.npz', result))
    grant = e.permitted(start, plan, response, result, arms=ARMS)
    seal['grants'] = b.d.seal(out/'grants.npz', grant)
    states = e.replay(source, start, plan, response, result, grant, arms=ARMS)
    seal['decisions'] = b.d.seal(out/'decisions.npz', states)
    stats = e.score(source, start, plan, result, grant, states, arms=ARMS)
    for name, tag, k in ARMS:
        for f, scene in enumerate(e.SCENES):
            mask = result['index'][:, 0] == f
            idx = result['index'][mask, 1]
            costs = result['costs'][mask]
            if k == 16:
                require(np.array_equal((costs[:, 0] >= 0) & (costs[:, 0] <= 16),
                                       grant[name][f, idx]), 'achieve every feasible stop')
            stats[name][scene]['can_carry_all_16'] = int(((costs[:, 1] >= 0) & (costs[:, 1] <= 16)).sum())
    oracle = hindsight(source, start, plan, response, result, grant, states)
    seal['offline'] = b.d.seal(out/'offline.npz', oracle)
    rows = oracle['rows']
    bounds = {str(k): dict(possible=int((rows[:, 4] <= k).sum()), brake=int((rows[:, 5] <= k).sum()),
                          complete=int((rows[:, 6] <= k).sum()),
                          family=np.bincount(rows[rows[:, 4] <= k, 1]//36, minlength=3).tolist())
              for k in e.K}
    seal['summary'] = dump(out/'summary.json', dict(policies=stats, offline=bounds,
                           minimum_histogram=np.bincount(rows[:, 4], minlength=65).tolist()))
    dump(out/'done.json', seal)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
