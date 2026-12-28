"""C22-E. Retain measurements for an already planned second look, within one action."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import renew as d, segment as b

PIN = 'cae5de7227d4043c95d36d3883bc3e810130111d91cd1740355083ce6b89a564'
K = (0, 1, 4, 16, 64)
TIMES = (.375, .5, .625, .75)
SCENES = b.timed.SCENARIOS
LEARN = ('geometry', 'H', 'E', 'opposite_H')
TAGS = ('spread', 'frozen', 'greedy', *LEARN)


def read(source, name, fields=None):
    return b.replay.load(source, PIN, name, fields)


def subset(data, prefix):
    return {key[len(prefix):]: v for key, v in data.items() if key.startswith(prefix)}


def fit_cross(x, y, groups):
    """Center within query. Never estimate a scale from another held-out query."""
    require(x.shape[:2] == y.shape and groups.shape == x.shape[:1]
            and np.array_equal(np.unique(groups), np.arange(3)), 'family split')
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    pred = np.empty_like(y)
    weights = []
    for g in range(3):
        test = groups == g
        u, v = x[~test].reshape(-1, x.shape[-1]), y[~test].ravel()
        scale = np.sqrt((u*u).mean(0))
        active = scale > 1.e-12
        u = u[:, active] / scale[active]
        a = u.T @ u / len(v) + .001*np.eye(u.shape[1])
        target = u.T @ v / len(v)
        w = np.linalg.solve(a, target)
        require(np.max(abs(a @ w - target)) < 1.e-10, 'fit residual')
        coef = np.zeros_like(scale)
        coef[active] = w / scale[active]
        pred[test] = x[test] @ coef
        weights.append(coef)
    require(np.isfinite(pred).all(), 'credit model')
    return pred, np.stack(weights)


def credit(bits, mask):
    """Conserve unit mass per actually excluded cell, including redundant rays."""
    total = bits.sum(0)
    weights = mask / np.maximum(1, total)
    return (bits * weights).sum(1) / max(1, int(mask.sum()))


def greedy(bits, halt, path):
    """Prioritize covering braking deficiencies, break ties by suffix coverage."""
    available = np.ones(len(bits), bool)
    targets = [halt.copy(), path.copy()]
    order = []
    for _ in range(len(bits)):
        a, c = [(bits & mask).sum(1) for mask in targets]
        priority = a*(bits.shape[1]+1) + c
        winner = np.where(available, priority, -1).argmax()
        order.append(winner)
        available[winner] = False
        for mask in targets:
            mask[bits[winner]] = False
        if not priority[winner]:
            order.extend(np.flatnonzero(available))
            break
    return np.asarray(order)


@lru_cache(None)
def raster(axis):
    r = b.b.incidence(axis)
    # Stable order for duplicate pixels is irrelevant to binary exclusion.
    indices = np.argsort(r.pixel, kind='stable')
    edge = np.searchsorted(r.pixel[indices], np.arange(r.width+1))
    return r, [indices[lo:hi] for lo, hi in zip(edge, edge[1:])]


def exclusions(axis, columns, xyz, cells):
    r, per_column = raster(axis)
    xyz_range = np.linalg.norm(xyz[:, :2] - b.expiry.CAMERA, axis=1) - b.clearance.GUARD
    bits = np.zeros((len(columns), len(cells)), bool)
    bits[:, r.origin[cells]] = True
    local = np.full(r.count, -1)
    local[cells] = np.arange(len(cells))
    for slot, col in enumerate(columns):
        idx = per_column[col]
        ids = local[r.cell[idx[r.need[idx] < xyz_range[slot]]]]
        bits[slot, ids[ids >= 0]] = True
    require(np.array_equal(bits.any(0), ~b.possible(axis, columns, xyz)[cells]), 'exclusion')
    return bits


def features(a, pred, row, cols, xyz):
    i, side, j = row
    axis = a['axes'][i, side]
    length = b.d.LENGTHS[j]
    theta = b.b.THETA[cols]
    end = length * axis - b.expiry.CAMERA
    delta = theta - np.arctan2(*end)
    along = xyz[:, :2] @ axis
    across = xyz[:, :2] @ np.array([-axis[1], axis[0]])
    gap = np.hypot(across, along-along.clip(.5*length, length))
    geo = np.stack([delta, abs(delta), delta**2, along, abs(across), gap,
                    (along-length), length*abs(delta), length*gap], -1)
    blocks = np.arctan(((a['ids'][i, side] % 26+.5)*32-416) / b.d.K[0, 0])
    # One horizontal block at the optical axis supplies an angular unit.
    distance = abs(theta[:, None] - blocks[None, :]) / np.arctan(32/b.d.K[0, 0])
    kernel = 1. / (1. + distance**2)
    out = dict(geometry=geo)
    for tag in LEARN[1:]:
        peak = pred[tag+'_rank'][i, side, j]
        lift = kernel @ pred[tag+'_tile'][i, side, :, j].astype(float) / kernel.sum(1)
        focus = kernel[:, peak]
        risk = pred[tag+'_risk'][i, side, j]
        out[tag] = np.column_stack([geo, lift, focus, geo*risk, geo*lift[:, None], geo*focus[:, None]])
    focus = d.c.priority(a, pred, i, side, j, xyz)['H']
    out['frozen'] = np.argsort(np.min(abs(theta[:, None]-focus), axis=1), kind='stable')
    order = np.argsort(theta, kind='stable')
    spread = [order[0], order[-1]]
    dist = abs(theta[:, None]-theta[spread]).min(1)
    dist[spread] = -1
    while len(spread) < len(cols):
        x = dist.argmax()
        spread.append(x)
        dist = np.minimum(dist, abs(theta-theta[x]))
        dist[x] = -1
    out['spread'] = np.asarray(spread)
    return out


def first_stage(source, scored):
    start = read(source, 'start', ('initial', 'axes', 'grant'))
    plan = subset(read(source, 'requests'), 'near_two__')
    rows = plan['rows']
    require(np.array_equal(rows, np.argwhere(start['initial'] == 'UNKNOWN'))
            and len(rows) == 189 and np.all(plan['t'] == TIMES[0])
            and np.all(plan['q'] == TIMES[1]) and plan['columns'].shape == (189, 64), 'schedule')
    replies = read(source, 'initial', [scene+'_near_two__xyz' for scene in SCENES])
    a = b.replay.load(scored, b.value.SCORED, 'observed', ('axes', 'ids'))
    pred = b.replay.load(scored, b.value.SCORED, 'requests')
    require(np.array_equal(a['axes'], start['axes']), 'axes')
    first = np.empty((len(SCENES), len(rows)), dtype='U7')
    samples = []
    for f, scene in enumerate(SCENES):
        data = replies[scene+'_near_two__xyz']
        for r, (i, side, j) in enumerate(rows):
            axis = tuple(a['axes'][i, side])
            cols, xyz = plan['columns'][r], data[r]
            verdict, _ = b.verify(axis, j, .5, .375, cols, xyz, plan['path'][r])
            first[f, r] = verdict
            if verdict != 'UNKNOWN':
                continue
            halt, path = [np.unpackbits(plan[name][r], count=len(d.grid())).astype(bool)
                          for name in ('halt', 'path')]
            cells = np.flatnonzero(halt | path)
            bits = exclusions(axis, cols, xyz, cells)
            masks = halt[cells], path[cells]
            y = credit(bits, masks[0]) + credit(bits, masks[1])
            x = features(a, pred, rows[r], cols, xyz)
            x['greedy'] = greedy(bits, *masks)
            degree = bits.sum(0)
            unique = int(bits[:, masks[0] & (degree == 1)].any(1).sum())
            samples.append((f, r, x, y, unique))
    index = np.asarray([(f, r) for f, r, *_ in samples])
    require(np.array_equal(index, np.argwhere(first == 'UNKNOWN')), 'unresolved set')
    groups = rows[index[:, 1], 0] // 36
    target = np.stack([item[3] for item in samples])
    evidence = dict(first=first, index=index, groups=groups, target=target,
                    mandatory=np.array([item[4] for item in samples]))
    for tag in TAGS:
        x = np.stack([item[2][tag] for item in samples])
        if tag in LEARN:
            score, coef = fit_cross(x, target, groups)
            order = np.argsort(-score, axis=1, kind='stable')
            evidence[tag+'_scores'] = score
            evidence[tag+'_weights'] = coef
        else:
            order = x
        require(np.all(np.sort(order, axis=1) == np.arange(64)), 'order')
        evidence[tag] = order
    return start, plan, replies, evidence


def policies():
    return [(f'{tag}_{k}', tag, k) for k in K for tag in TAGS if k not in (0, 64) or tag == 'greedy']


def permitted(start, plan, replies, learned, *, arms=None):
    """Recompute stop authorization from the retained measurements alone."""
    grant = {}
    for name, tag, k in (policies() if arms is None else arms):
        used = np.zeros_like(learned['first'], bool)
        for n, (f, r) in enumerate(learned['index']):
            i, side, j = plan['rows'][r]
            if start['grant'][i, side, j, -1]:
                used[f, r] = True
            elif k:
                keep = learned[tag][n, :k]
                pending = b.possible(tuple(start['axes'][i, side]), plan['columns'][r, keep],
                                     replies[SCENES[f]+'_near_two__xyz'][r, keep])
                halt = np.unpackbits(plan['halt'][r], count=len(pending)).astype(bool)
                used[f, r] = not (pending & halt).any()
                require(not used[f, r] or learned['mandatory'][n] <= k, 'singleton bound')
        grant[name] = used
    for used in grant.values():
        require(not (used & ~grant['greedy_64']).any(), 'unexpected new authorization')
    return grant


def replay(source, start, plan, replies, learned, grant, *, arms=None):
    """Only the preplanned directions and their observed ranges may cross the second boundary."""
    controls = read(source, 'followup', [s+'_near_renew__'+k for s in SCENES for k in ('index', 'columns')])
    observed = read(source, 'decisions', [s+'_near_renew__xyz' for s in SCENES])
    states = {}
    for name, tag, k in (policies() if arms is None else arms):
        verdict = learned['first'].copy()
        for f, scene in enumerate(SCENES):
            key = scene+'_near_renew__'
            ready = np.flatnonzero(grant['greedy_64'][f])
            require(np.array_equal(ready, controls[key+'index']), 'recover second requests')
            for row, r in enumerate(ready):
                if not grant[name][f, r]:
                    continue
                i, side, j = plan['rows'][r]
                axis = tuple(start['axes'][i, side])
                residual = np.unpackbits(plan['path'][r], count=len(d.grid())).astype(bool)
                if k:
                    n = np.flatnonzero((learned['index'] == (f, r)).all(1)).item()
                    keep = learned[tag][n, :k]
                    residual &= b.possible(axis, plan['columns'][r, keep],
                                           replies[scene+'_near_two__xyz'][r, keep])
                active = d.carry(j, .75, .625, residual, .375)
                verdict[f, r], _ = b.verify(axis, j, .75, .625, controls[key+'columns'][row],
                                             observed[key+'xyz'][row], np.packbits(active))
        states[name] = verdict
    return states


def score(source, start, plan, learned, grant, states, *, arms=None):
    reference = read(source, 'decisions', [s+'_near_renew__'+k for s in SCENES for k in ('state', 'clock')])
    truth = read(source, 'scores', ('gap', 'last', 'stopped'))
    gap = truth['gap']
    y = np.where(gap < -b.EPS, 'PENETRATION', np.where(gap > b.EPS, 'FREE', 'CONTACT'))
    rows = plan['rows']
    ix = tuple(rows.T)
    family = rows[:, 0] // 36
    stats = {}
    for name, tag, k in (policies() if arms is None else arms):
        current = {}
        for f, scene in enumerate(SCENES):
            key = scene+'_near_renew__'
            state = start['initial'].copy()
            state[ix] = states[name][f]
            answer = reference[key+'state']
            require(not ((state == 'PASS') & (answer != 'PASS')).any()
                    and np.array_equal(state == 'REJECT', answer == 'REJECT'), 'fixed second response')
            use = grant[name][f]
            q = np.where(use, .75, .5)
            if k == 64:
                require(np.array_equal(state, answer) and np.array_equal(q, reference[key+'clock']),
                        'full reconstruction')
            require(np.all(q <= truth['last'][f][ix]+1.e-10), 'late brake')
            end = np.full(state.shape, -1.)
            end[ix] = q
            idx = np.where(end < 0, 0, np.searchsorted(b.TICKS, end)+1)
            stopped = np.take_along_axis(truth['stopped'][f], idx[..., None], -1)[..., 0]
            actual = np.where(state == 'PASS', gap[f], stopped)
            require(np.all(stopped[ix] >= -b.EPS) and actual.min() >= -b.EPS
                    and not ((state == 'REJECT') & (gap[f] >= -b.EPS)).any(), 'execution')
            full = grant['greedy_64'][f]
            old = start['grant'][ix][:, -1]
            success = use & (state[ix] == 'PASS')
            loss = full & (answer[ix] == 'PASS') & (state[ix] != 'PASS')
            selection = learned['index'][:, 0] == f
            order = learned[tag][selection, :k]
            baseline = learned['geometry'][selection, :k]
            different = np.any(np.sort(order, 1) != np.sort(baseline, 1), axis=1)
            forced = learned['mandatory'][selection]
            eligible = (full & ~old)[learned['index'][selection, 1]]
            table = b.clearance.metrics(y[f], start['initial'], state)['table']
            current[scene] = dict(table=table, actual_min_gap=float(actual.min()),
                unresolved_first=int(selection.sum()), kept=int(selection.sum())*k,
                second=int(use.sum()), original=int((use & old).sum()), extended=int((use & ~old).sum()),
                grant_lost=int((full & ~use).sum()), insufficient_k=int((eligible & (forced > k)).sum()),
                old_pass=int((success & old).sum()), extra_pass=int((success & ~old).sum()),
                lost_no_grant=int((loss & ~use).sum()), lost_after_grant=int((loss & use).sum()),
                early_stop=int((~use & (state[ix] != 'PASS')).sum()),
                late_stop=int((use & (state[ix] != 'PASS')).sum()),
                changed_vs_geometry=int(different.sum()), columns=int(648*416+189*64+use.sum()*64),
                extension_by_family=[int((success & ~old & (family == g)).sum()) for g in range(3)])
        stats[name] = current
    return stats


def main(out, source, scored):
    start, plan, replies, learned = first_stage(source, scored)
    saved = dict(parent=PIN, historical=b.value.SCORED, selection=b.d.seal(out/'selection.npz', learned))
    grant = permitted(start, plan, replies, learned)
    saved['grants'] = b.d.seal(out/'grants.npz', grant)
    states = replay(source, start, plan, replies, learned, grant)
    saved['decisions'] = b.d.seal(out/'decisions.npz', states)
    stats = score(source, start, plan, learned, grant, states)
    saved['summary'] = dump(out/'summary.json', dict(policies=stats, budgets=list(K), times=list(TIMES),
        rows_by_family=np.bincount(learned['groups']).tolist()))
    dump(out/'done.json', saved)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
