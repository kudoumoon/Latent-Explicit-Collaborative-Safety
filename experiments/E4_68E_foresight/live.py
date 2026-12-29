"""E4.68-E. Precommit C22-B requests, replay paid columns, then attach offline labels.

All plans for one action use the same departure state, clock and 416-column pool.
The additional 416-column reference is excluded from the competing plans. A grid
cell is a possible obstacle position, not an equally likely motion or an object.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C5_value.signals import tensor
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C18_validity import stress
from experiments.E4_68D_update import dynamic as d
from wms.safemove import require
from wms.spatial import EPS

seg, SCENES = d.seg, d.SCENES
HY = '19b4eaafb4f046b40f7385bae370810c4aaf578948cf5221b477003afaaa1445'
INDEX = 'a8b8befdc7b18a5a7737dd5f14714ad381dbc697bf2a1df39019ec0e5747f494'
BUDGETS = (1, 4, 16, 32)
TAGS = ('near', 'spread', 'left', 'right', 'mixed', 'cover', 'stab')
MODES = tuple(f'{tag}{k}' for k in BUDGETS for tag in TAGS)
COST = np.repeat(BUDGETS, len(TAGS))
FEATURES = ('length', 'decision', 'acquired', 'axis_x', 'axis_y', 'arrival',
            'old_margin', 'bound_margin', 'old_points', 'needed', 'reachable',
            'nearest_depth', 'anchor_angle', 'cost', 'angle_min', 'angle_max',
            'angle_mean', 'angle_std', 'anchor_distance', 'anchor_offset',
            'goal_distance', 'overlap', 'witness_fraction', 'ideal_coverage', 'stale_coverage')


def tiles(state, ids):
    """Raw HY B33. Row-major 2x2 cells of each registered 32x32 image block."""
    require(state.shape == (4, 30, 52, 2048) and state.dtype == torch.bfloat16
            and ids.shape == (2, 9) and ids.dtype.kind in 'iu'
            and len(np.unique(ids)) == 18
            and all(np.array_equal(seq, seg.d.slate(seq[4])) for seq in ids), 'B33 addresses')
    v, u = np.divmod(ids[..., None], 26)
    y = 2*v + [0, 0, 1, 1]
    x = 2*u + [0, 1, 0, 1]
    return state[1:3].permute(1, 2, 0, 3)[y, x]


def history(out, scored, hy, axes):
    parent = check(scored, seg.value.SCORED)
    capture = check(hy, HY)
    index = json.loads(_checked(hy/'index.json', capture['index']))
    require(parent['hy'] == HY and parent['source'] == capture['source'] == stress.PANEL
            and index['source'] == INDEX and len(index['records']) == 108, 'C18 ancestry')
    obs = seg.replay.load(scored, seg.value.SCORED, 'observed',
                          ('axes', 'pose', 'ids', 'H', 'RGB', 'gap', 'old', 'low'))
    pose = [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1], [0, 0, 0, 1]]
    require(np.array_equal(axes, obs['axes']) and obs['pose'].shape == (108, 4, 4)
            and np.allclose(obs['pose'], pose, atol=1.e-10, rtol=0.)
            and all(np.isfinite(x).all() for x in obs.values()), 'C18/C22 registration')
    raw = torch.empty((108, 2, 9, 4, 2, 2048), dtype=torch.bfloat16)
    for i, rec in enumerate(index['records']):
        h = tensor(hy/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
        raw[i] = tiles(h, obs['ids'][i])
    with (out/'raw.pt').open('xb') as stream:
        torch.save(raw, stream)
    return obs, digest(out/'raw.pt')


def required_ranges(raster, active, pool):
    """Per-ray exclusion thresholds restricted to still reachable cells."""
    require(active.shape == (raster.count,) and active.dtype == bool and active.any()
            and pool.shape == (416,) and len(np.unique(pool)) == 416
            and np.all((0 <= pool) & (pool < raster.width)), 'grid and pool')
    order = np.full(raster.width, -1, int)
    order[pool] = np.arange(len(pool))
    take = active[raster.cell] & (order[raster.pixel] >= 0)
    need = np.full((len(pool), active.sum()), np.inf)
    need[order[raster.pixel[take]], (active.cumsum()-1)[raster.cell[take]]] = raster.need[take]
    need[:, raster.origin[active]] = 0.
    return need


def rankings(theta, angle, projections, ideal):
    """Only departure geometry is available. Ties in coverage favor the old anchor."""
    n = max(BUDGETS)
    delta = theta-angle
    near = np.argsort(abs(delta), kind='stable')
    spread = seg.cover.complete(theta, [theta.argmin(), theta.argmax()], n)
    left = near[delta[near] < 0.]
    right = near[delta[near] > 0.]
    require(len(left) >= n and len(right) >= n, 'one-sided quota')
    mixed, cover = [], []
    offsets = abs(projections[:, None]-theta)
    uncovered = ideal.copy()
    for j in range(n):
        chosen = int(offsets[j % 3].argmin())
        offsets[:, chosen] = np.inf
        mixed.append(chosen)
        gain = uncovered.sum(1)
        gain[cover] = -1
        best = near[gain[near].argmax()]
        cover.append(best)
        uncovered[:, uncovered[best].copy()] = False
    return dict(near=near[:n], spread=spread, left=left[:n], right=right[:n],
                mixed=np.array(mixed), cover=np.array(cover))


def stabbing(theta, ideal, near, budget):
    """Buy a minimum angular hitting set if feasible, then fill with near rays."""
    order = np.argsort(theta, kind='stable')
    visible = ideal[order]
    size = visible.sum(0)
    if (size == 0).any():
        return near[:budget]
    low = visible.argmax(0)
    high = len(order)-1-visible[::-1].argmax(0)
    require((size == high-low+1).all(), 'non-contiguous ray support')
    left = np.full(len(order), -1, int)
    np.maximum.at(left, high, low)
    core = order[seg.cover.stab(left)]
    if len(core) > budget:
        return near[:budget]
    return np.concatenate((core, near[~np.isin(near, core)]))[:budget]


def propose(job, pool):
    info, axis, cols, xy, hits, active, original = job
    need = required_ranges(seg.b.incidence(tuple(axis)), active, pool)
    theta = d.THETA[pool]
    anchor = info['nearest_col']
    angle = d.THETA[anchor]
    source = xy[cols == anchor].reshape(2)-d.CAMERA
    offsets = info['acquired']*np.array([-d.V, 0., d.V])[:, None]*axis
    directions = source+offsets
    projections = np.arctan2(directions[:, 0], directions[:, 1])
    goal = np.arctan2(*(info['length']*axis-d.CAMERA))
    ideal = np.isfinite(need)
    ranks = rankings(theta, angle, projections, ideal)
    require(all(np.array_equal(ranks[k][:16], original[k+'16']) for k in ('near', 'spread')),
            'D4 comparison')
    # Nearest departure ray is a stale visibility predictor only. It cannot
    # exclude any cell in the verifier, even in the fixed-motion scenario.
    nearest = abs(theta[:, None]-d.THETA[cols]).argmin(1)
    estimate = d.ranges(xy)[nearest]-seg.clearance.GUARD
    stale = estimate[:, None] > need
    selected = np.full((len(MODES), max(BUDGETS)), -1, int)
    geometry = []
    common = dict(info, axis_x=axis[0], axis_y=axis[1], anchor_angle=angle)
    for m, (tag, k) in enumerate(zip(TAGS*len(BUDGETS), COST, strict=True)):
        idx = stabbing(theta, ideal, ranks['near'], k) if tag == 'stab' else ranks[tag][:k]
        chosen = pool[idx]
        selected[m, :k] = idx
        a = theta[idx]
        repeat = np.isin(cols, chosen)
        features = dict(common, cost=k, angle_min=a.min(), angle_max=a.max(),
                        angle_mean=a.mean(), angle_std=a.std(), anchor_distance=abs(a-angle).min(),
                        anchor_offset=a.mean()-angle, goal_distance=abs(a-goal).min(),
                        overlap=repeat.sum()/k, witness_fraction=(repeat & hits).sum()/max(1, hits.sum()),
                        ideal_coverage=ideal[idx].any(0).mean(), stale_coverage=stale[idx].any(0).mean())
        geometry.append([features[name] for name in FEATURES])
    return selected, np.asarray(geometry)


def requests(start, plan, old, obs):
    jobs = d.contracts(start, plan, old)
    pool = plan['columns']
    selected, geometry = map(np.stack, zip(*(propose(job, p)
                                           for job, p in zip(jobs, pool, strict=True)), strict=True))
    valid = np.arange(max(BUDGETS)) < COST[:, None]
    require(np.array_equal(selected >= 0, np.broadcast_to(valid, selected.shape))
            and np.isfinite(geometry).all(), 'plan layout')
    columns = np.where(valid, np.take_along_axis(pool[:, None], selected, axis=2), -1)
    angles = np.where(valid, d.THETA[columns], 0.)
    for m, k in enumerate(COST):
        require((np.diff(np.sort(columns[:, m, :k]), axis=1) > 0).all(), 'repeated payment')
    meta = {name: np.array([job[0][name] for job in jobs])
            for name in ('reachable', 'needed', 'old_points', 'decision', 'acquired', 'nearest_col')}
    inputs = dict(**obs, **meta, rows=plan['rows'], pool=pool, cost=COST, modes=np.array(MODES),
                  columns=columns, angles=angles, geometry=geometry, features=np.array(FEATURES))
    return jobs, selected, inputs


def replay(jobs, selected, inputs, readings):
    """The verifier gets exactly the requested coordinates and measured ranges."""
    require(readings.shape == (len(SCENES), len(jobs), 416), 'depth bank')
    paid = np.zeros((len(SCENES),)+selected.shape)
    records = []
    for f, scene in enumerate(SCENES):
        for r, job in enumerate(jobs):
            for m, k in enumerate(COST):
                cols = inputs['columns'][r, m, :k]
                depth = readings[f, r, selected[r, m, :k]]
                paid[f, r, m, :k] = depth
                records.append(dict(scene=scene, mode=MODES[m], **d.predict(job, cols, depth)))
            full = d.predict(job, inputs['pool'][r], readings[f, r])
            records.append(dict(scene=scene, mode='all416', **full))
    return records, paid


def alternatives(paid, gap, branch_gap):
    """Exact ties under this noise-free sensor. All counterfactuals are offline."""
    require(paid.ndim == 4 and paid.shape[:2] == gap.shape
            and branch_gap.shape == gap.shape+(len(SCENES),)
            and np.isfinite(paid).all() and np.isfinite(branch_gap).all(), 'motion comparison')
    same = (paid[:, None] == paid[None]).all(-1)
    risky = gap < -EPS
    different = risky[:, None] != risky[None]
    ambiguous = (same & different[..., None]).any(1)
    branch = branch_gap < -EPS
    bad = branch.sum(-1)[None, ..., None]
    good = len(SCENES)-bad
    possible_danger = (same*bad).sum(1)
    possible_legal = (same*good).sum(1)
    return dict(ambiguous=ambiguous, displaced=(~same).sum(1),
                branch_ambiguous=(possible_danger > 0) & (possible_legal > 0),
                eliminated_danger=((~same)*bad).sum(1), eliminated_legal=((~same)*good).sum(1),
                eliminated=(~same).sum(1)*len(SCENES), possible_danger=possible_danger,
                possible_legal=possible_legal)


def reference(folder, x):
    from experiments.E4_68D_update import reversal
    prior = seg.replay.load(folder, d.B1, 'scores', ('gap', 'stopped'))
    i, side, j = x['rows'].T
    q, t = x['decision'], x['acquired']
    gap = prior['gap'][:, i, side, j]
    stop = prior['stopped'][:, i, side, j, np.searchsorted(seg.TICKS, q)+1]
    branch = np.empty(gap.shape+(len(SCENES), 2))
    for f, r, g in np.ndindex(branch.shape[:-1]):
        branch[f, r, g] = reversal.branch(i[r], side[r], j[r], SCENES[f], SCENES[g], t[r], q[r])
    require(np.isfinite(branch).all() and (branch[..., 1] >= -EPS).all()
            and all(np.allclose(branch[f, :, f], np.stack((gap[f], stop[f]), 1),
                                rtol=0., atol=1.e-10) for f in range(len(SCENES))),
            'continuation or stop reference')
    hazard = branch[..., 0] < -EPS
    labels = dict(gap=gap, truth=d.labels(gap), stop=stop, branch_gap=branch[..., 0],
                  branch_stop=branch[..., 1], intrinsic=hazard.any(2) & ~hazard.all(2))
    return labels, d.labels(prior['gap'])


def validate(y):
    danger = (y['gap'] < -EPS)[..., None]
    for key in ('fresh', 'carry'):
        state = y[key]
        allowed, blocked = state == 'PASS', state == 'REJECT'
        actual = np.where(allowed, y['gap'][..., None], y['stop'][..., None])
        require(np.isin(state, seg.d.OUTCOMES).all() and np.all(actual >= -EPS)
                and not (allowed & (y['possible_danger'] > 0)).any()
                and not (blocked & (y['possible_legal'] > 0)).any(), 'invalid continuation or veto')
    require(not ((y['fresh'] != 'UNKNOWN') & (y['fresh'] != y['carry'])).any()
            and (y['left_carry'] <= y['left']).all(), 'lost fresh evidence')
    state = y['carry']
    return dict(resolved=state != 'UNKNOWN', unresolved_danger=(state == 'UNKNOWN') & danger,
                resolved_danger=(state == 'REJECT') & danger,
                resolved_legal=(state == 'PASS') & ~danger, false_pass=(state == 'PASS') & danger,
                false_reject=(state == 'REJECT') & ~danger)


def targets(folder, x, records, paid):
    y, truth = reference(folder, x)
    y.update(alternatives(paid, y['gap'], y['branch_gap']))
    full = {}
    for key in ('fresh', 'carry', 'left', 'left_carry', 'nearest_event', 'fresh_margin', *d.EVENTS):
        values = np.array([r[key] for r in records]).reshape(len(SCENES), len(x['rows']), -1)
        y[key], full[key] = values[..., :-1], values[..., -1]
    i, s, j = x['rows'].T
    original = seg.replay.load(folder, d.B1, 'decisions', ('live__state',))['live__state']
    require(np.array_equal(original[:, i, s, j], full['fresh']), 'C22-B full replay')
    for key in ('fresh', 'carry'):
        state = y[key]
        require(not ((state != 'UNKNOWN') & (state != full[key][..., None])).any(),
                'inconsistent with full review')
        require(not (((full[key] == 'PASS') & (y['branch_gap'].min(-1) < -EPS)) |
                     ((full[key] == 'REJECT') & (y['branch_gap'].max(-1) >= -EPS))).any(),
                'full review incompatible with successor')
    reached = x['reachable'][:, None]
    y['removed'] = reached-y['left_carry']
    y['shrink'] = y['removed']/reached
    geometric = x['geometry'][..., FEATURES.index('ideal_coverage')]
    require(((y['shrink'] >= 0.) & (y['shrink'] <= geometric+1.e-12)).all()
            and (sum(y[key] for key in d.EVENTS) == x['old_points'][:, None]).all()
            and (y['left_carry'] >= full['left_carry'][..., None]).all(), 'evidence accounting')
    y.update(validate(y))
    y.update({'all_'+key: v for key, v in full.items()})
    return y, truth


def summarize(initial, truth, x, y):
    report = dict(histories=108, actions=648, pending=len(x['rows']), initial_cost=648*416,
                  modes={}, scenes=SCENES)
    pending = initial == 'UNKNOWN'
    rows = []
    for m, (tag, k) in enumerate(zip(MODES+('all416',), [*COST, 416], strict=True)):
        summary = dict(cost=int(k), extra=int(k)*len(x['rows']), scenes={})
        for f, scene in enumerate(SCENES):
            row = {}
            for key in ('fresh', 'carry'):
                state = initial.copy()
                state[pending] = y['all_'+key][f] if tag == 'all416' else y[key][f, :, m]
                row[key] = d.table(truth[f], state)
                require(row[key]['PENETRATION_PASS'] == row[key]['FREE_REJECT']
                        == row[key]['CONTACT_REJECT'] == 0, 'all-action certificate')
            if tag != 'all416':
                fields = ('resolved', 'unresolved_danger', 'removed', 'refuted', 'ambiguous',
                          'branch_ambiguous', 'eliminated_danger', 'false_pass', 'false_reject')
                row.update({name: int(y[name][f, :, m].sum()) for name in fields})
                row['mean_shrink'] = float(y['shrink'][f, :, m].mean())
                for r, (i, side, j) in enumerate(x['rows']):
                    detail = {name: value[f, r, m] for name, value in y.items()
                              if value.shape == y['carry'].shape}
                    rows.append(dict(scene=scene, history=i, side=side, prefix=j, mode=tag,
                                     cost=k, truth=y['truth'][f, r], gap=y['gap'][f, r],
                                     stop=y['stop'][f, r], intrinsic=y['intrinsic'][f, r], **detail))
            summary['scenes'][scene] = row
        report['modes'][tag] = summary
    return report, rows


def main(out, folder, fresh, scored, hy):
    torch.set_num_threads(1)
    start = seg.replay.load(folder, d.B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    data = seg.replay.load(folder, d.B1, 'requests', ['live__'+k for k in fields])
    plan = {k: data['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'departure instrument')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    obs, raw = history(out, scored, hy, start['axes'])
    jobs, selected, x = requests(start, plan, old, obs)
    files = dict(raw=raw, inputs=seg.d.seal(out/'inputs.npz', x))
    readings = seg.replay.load(folder, d.B1, 'decisions', ('live__depth',))['live__depth']
    records, paid = replay(jobs, selected, x, readings)
    files['predictions'] = d.save_csv(out/'predictions.csv', records)
    files['receipts'] = seg.d.seal(out/'receipts.npz', dict(paid=paid))
    y, truth = targets(folder, x, records, paid)
    files['targets'] = seg.d.seal(out/'targets.npz', y)
    report, rows = summarize(start['initial'], truth, x, y)
    files['reviews'] = d.save_csv(out/'reviews.csv', rows)
    files['summary'] = dump(out/'summary.json', report)
    parents = dict(folder=d.B1, fresh=seg.b.NEW, scored=seg.value.SCORED, hy=HY)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), parents=parents, **files)),
          flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
